//! The renderer on wgpu: instance arrays in, a few draw calls out.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};

use super::*;
use crate::theme::Theme;

pub const SURFACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
/// What a frame is drawn into, and what tells when it is drawn.
pub type Target = wgpu::TextureView;
pub type Sent = wgpu::SubmissionIndex;

/// A picture the GPU draws into and a Core Animation layer shows as it is, its `contents`: it goes to the screen with whatever else
/// changes in the same transaction. (That a `CAMetalLayer` does so too is a promise it doesn't keep while its size changes: now and
/// then there is nothing in it for a refresh.)
#[cfg(target_os = "macos")]
pub struct LayerPicture {
    /// An `IOSurface`, BGRA.
    surface: objc2::rc::Retained<objc2::runtime::AnyObject>,
    pub texture: wgpu::Texture,
}

#[cfg(target_os = "macos")]
impl LayerPicture {
    pub fn new(gpu: &Gpu, width: u32, height: u32) -> Option<Self> {
        use objc2::rc::{Allocated, Retained};
        use objc2::{class, msg_send, runtime::AnyObject};
        use objc2_foundation::NSString;
        // (the keys' values are IOSurface.h's: `IOSurfacePropertyKeyWidth` and the others)
        const BGRA: u32 = u32::from_be_bytes(*b"BGRA");
        // SAFETY: Foundation's and IOSurface's own calls, with the types they take; nil, for no memory, is looked for
        let surface: Option<Retained<AnyObject>> = unsafe {
            let properties: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), dictionary];
            for (key, value) in [("IOSurfaceWidth", width), ("IOSurfaceHeight", height), ("IOSurfaceBytesPerElement", 4), ("IOSurfacePixelFormat", BGRA)] {
                let value: Retained<AnyObject> = msg_send![class!(NSNumber), numberWithUnsignedInt: value];
                let _: () = msg_send![&*properties, setObject: &*value, forKey: &*NSString::from_str(key)];
            }
            let surface: Allocated<AnyObject> = msg_send![class!(IOSurface), alloc];
            msg_send![surface, initWithProperties: &*properties]
        };
        let surface = surface?;
        // SAFETY: an IOSurface is an IOSurfaceRef, of the format and size just asked for
        let texture = unsafe { surface_texture(&gpu.device, Retained::as_ptr(&surface).cast_mut().cast(), width, height, wgpu::TextureUsages::RENDER_ATTACHMENT) }?;
        Some(Self { surface, texture })
    }

    /// What a layer takes as its `contents`: the `IOSurface`.
    pub fn contents(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.surface).cast_mut().cast()
    }

    /// It is on screen, or on its way there: not to be drawn into.
    pub fn in_use(&self) -> bool {
        // SAFETY: a BOOL property of IOSurface
        unsafe { objc2::msg_send![&*self.surface, isInUse] }
    }
}

/// A texture whose pixels are an `IOSurfaceRef`'s.
///
/// # Safety
/// The surface is BGRA and of this size, and is there for as long as the texture is drawn or drawn into.
#[cfg(target_os = "macos")]
unsafe fn surface_texture(device: &wgpu::Device, surface: *mut std::ffi::c_void, width: u32, height: u32, usage: wgpu::TextureUsages) -> Option<wgpu::Texture> {
    use objc2_metal::{MTLDevice, MTLPixelFormat, MTLResourceOptions, MTLStorageMode, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};
    use wgpu::hal::api::Metal;
    let drawn_into = usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
    // SAFETY: the raw device isn't kept past this call. The descriptor is what `newTextureWithDescriptor:iosurface:plane:` asks for of
    // plane 0 of a BGRA surface, which the caller holds alive.
    let raw = unsafe {
        let hal = device.as_hal::<Metal>()?;
        let descriptor = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::BGRA8Unorm, width as usize, height as usize, false);
        descriptor.setUsage(if drawn_into { MTLTextureUsage::RenderTarget } else { MTLTextureUsage::ShaderRead });
        descriptor.setStorageMode(MTLStorageMode::Shared);
        descriptor.setResourceOptions(MTLResourceOptions::StorageModeShared);
        hal.raw_device().newTextureWithDescriptor_iosurface_plane(&descriptor, &*surface.cast::<objc2_io_surface::IOSurfaceRef>(), 0)
    }?;
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    // SAFETY: `raw` is a 2D texture of this format and size, made on this device just now.
    Some(unsafe {
        let hal = wgpu::hal::metal::Device::texture_from_raw(raw, wgpu::TextureFormat::Bgra8Unorm, MTLTextureType::Type2D, 1, 1, wgpu::hal::CopyExtent { width, height, depth: 1 }, None);
        device.create_texture_from_hal::<Metal>(
            hal,
            &wgpu::TextureDescriptor { label: Some("surface"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Bgra8Unorm, usage, view_formats: &[] },
            if drawn_into { wgpu::TextureUses::COLOR_TARGET } else { wgpu::TextureUses::RESOURCE },
        )
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct Globals {
    viewport: [f32; 2],
    text_gamma: f32,
    noise_alpha: f32,
    mica_base: [f32; 4],
    mica_tint_a: [f32; 4],
    mica_tint_b: [f32; 4],
}

/// What the frames' boxes, pictures and words are read from: all of a frame in one buffer.
struct Instances {
    /// The GPU reads the memory the CPU writes, so each frame is written where it is read, into a buffer the GPU is done with. Elsewhere there
    /// is only `current`, which each frame is copied into.
    in_place: bool,
    current: Option<InstanceBuffer>,
    /// Those of earlier frames, handed back.
    spare: Vec<InstanceBuffer>,
}

struct InstanceBuffer {
    buffer: wgpu::Buffer,
    /// It can be written: the GPU is done with it.
    ready: Arc<AtomicBool>,
}

impl InstanceBuffer {
    fn new(device: &wgpu::Device, bytes: u64, in_place: bool) -> Self {
        let size = (bytes * 2).next_power_of_two().max(64 * 1024);
        let usage = wgpu::BufferUsages::VERTEX | if in_place { wgpu::BufferUsages::MAP_WRITE } else { wgpu::BufferUsages::COPY_DST };
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("instances"), size, usage, mapped_at_creation: in_place });
        Self { buffer, ready: Arc::new(AtomicBool::new(true)) }
    }
}

impl Instances {
    fn new(gpu: &Gpu) -> Self {
        Self { in_place: gpu.device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS), current: None, spare: Vec::new() }
    }

    /// A buffer of `bytes` for the next frame, filled by `write` a piece at a time: where it goes, and what.
    fn fill(&mut self, gpu: &Gpu, bytes: u64, write: impl FnOnce(&mut dyn FnMut(u64, &[u8]))) {
        if !self.in_place {
            let now = self.current.take().filter(|now| now.buffer.size() >= bytes).unwrap_or_else(|| InstanceBuffer::new(&gpu.device, bytes, false));
            if let Some(mut view) = wgpu::BufferSize::new(bytes).and_then(|size| gpu.queue.write_buffer_with(&now.buffer, 0, size)) {
                write(&mut |at, bytes| view.slice(at as usize..at as usize + bytes.len()).copy_from_slice(bytes));
            }
            self.current = Some(now);
            return;
        }
        // (the last frame's is only handed back now: until there is another, it may be drawn once more)
        if let Some(last) = self.current.take() {
            let ready = last.ready.clone();
            ready.store(false, Ordering::Relaxed);
            last.buffer.map_async(wgpu::MapMode::Write, .., move |done| ready.store(done.is_ok(), Ordering::Release));
            self.spare.push(last);
        }
        self.spare.retain(|spare| spare.buffer.size() >= bytes);
        let free = self.spare.iter().position(|spare| spare.ready.load(Ordering::Acquire));
        let now = free.map_or_else(|| InstanceBuffer::new(&gpu.device, bytes, true), |at| self.spare.swap_remove(at));
        if bytes > 0
            && let Ok(mut view) = now.buffer.get_mapped_range_mut(0..bytes)
        {
            write(&mut |at, bytes| view.slice(at as usize..at as usize + bytes.len()).copy_from_slice(bytes));
        }
        now.buffer.unmap();
        self.current = Some(now);
    }
}

struct GpuImage {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

/// What a live pass of the glass draws with: its pipelines, and the textures between the source and the plate.
/// What was on screen before the window's colours changed, fading out over what is there now.
struct Still {
    image: GpuImage,
    /// Where it is drawn and how much of it is left: one [`ImageInst`].
    inst: wgpu::Buffer,
    shows: bool,
}

struct PlateRenderer {
    shrink: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// How far apart a pass's values lie in `uniforms`.
    stride: u32,
    scratch: Vec<GpuImage>,
    /// When a pass last ran, so that its textures don't outlive the need for them.
    last_used: Option<std::time::Instant>,
}

/// Enough for an 8K source, halved down to a few pixels, then two passes for the blur.
const PLATE_PASSES: u32 = 16;
/// How long the textures between source and plate stay after their last use. Baked glass needs none, and they cost memory.
const PLATE_SCRATCH_KEEPS: std::time::Duration = std::time::Duration::from_secs(2);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlateUniform {
    step: [f32; 2],
    sigma: f32,
    saturate: f32,
}

/// The sizes a source goes through on its way to the target: halved for as long as that doesn't go below it, then the target's own.
fn shrink_sizes(source: (u32, u32), target: (u32, u32)) -> Vec<(u32, u32)> {
    let mut sizes = Vec::new();
    let (mut width, mut height) = source;
    while width / 2 >= target.0 && height / 2 >= target.1 {
        width /= 2;
        height /= 2;
        sizes.push((width, height));
    }
    if sizes.last().copied().unwrap_or(source) != target || sizes.is_empty() {
        sizes.push(target);
    }
    sizes
}

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    /// Picks a device. `surface` steers the choice towards one that can present to it.
    pub fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        // (only good where the GPU has no memory of its own)
        let in_place = if adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu { wgpu::Features::MAPPABLE_PRIMARY_BUFFERS } else { wgpu::Features::empty() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fluent"),
            required_features: in_place & adapter.features(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU device: {e}"))?;
        Ok(Self { instance, adapter, device, queue })
    }
}

pub struct Renderer {
    pub gpu: Arc<Gpu>,
    /// Each layer's boxes and glyphs in this frame's buffers. Kept so that a steady frame allocates nothing.
    ranges: Vec<(Range<u32>, Range<u32>)>,
    rect_pipeline: wgpu::RenderPipeline,
    glyph_pipeline: wgpu::RenderPipeline,
    image_pipeline: wgpu::RenderPipeline,
    mica_pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    /// What is in it.
    globals_now: Option<Globals>,
    globals_layout: wgpu::BindGroupLayout,
    /// Behind a lock because an atlas grows while the text is flushed, which only has the renderer to read.
    atlases: std::sync::Mutex<GlyphAtlases>,
    image_layout: wgpu::BindGroupLayout,
    image_sampler: wgpu::Sampler,
    instances: Instances,
    /// Where the pictures and the words start in this frame's buffer, and where they end. (The boxes come first.)
    kinds: [u64; 3],
    images: Vec<Option<GpuImage>>,
    queued_images: std::collections::HashMap<u32, GpuImage>,
    /// What holds each surface image's memory, for as long as it is the one showing.
    #[cfg(target_os = "macos")]
    surface_keeps: std::collections::HashMap<u32, Box<dyn Send>>,
    plate: PlateRenderer,
    still: Option<Still>,
}

/// The glyph atlases and the bind group that reads them with the globals.
struct GlyphAtlases {
    mask: wgpu::Texture,
    color: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

fn atlas_texture(device: &wgpu::Device, label: &str, size: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn globals_bind_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, globals: &wgpu::Buffer, mask: &wgpu::Texture, color: &wgpu::Texture) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("globals"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask.create_view(&Default::default())) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&color.create_view(&Default::default())) },
        ],
    })
}

pub struct AtlasUpload<'a> {
    pub data: &'a [u8],
    pub bytes_per_pixel: u32,
    /// The atlas's side, in pixels, which is also a row of `data`. An atlas that grew since the last upload gets a texture of the new size,
    /// and the upload after a growth holds everything placed before it.
    pub stride: u32,
    pub rect: [u32; 4],
}

fn instance_attrs<const N: usize>(attrs: &'static [wgpu::VertexAttribute; N], stride: u64) -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Instance, attributes: attrs }
}

const RECT_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    0 => Float32x4, 1 => Float32x4, 2 => Float32x4,
    3 => Unorm8x4, 4 => Unorm8x4, 5 => Unorm8x4, 6 => Unorm8x4,
    7 => Float32x4
];
const GLYPH_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x2, 1 => Uint16x4, 2 => Unorm8x4, 3 => Sint16x4, 4 => Uint32
];
const IMAGE_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4
];

impl Renderer {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fluent"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders.wgsl").into()) });

        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                texture_entry(1),
                texture_entry(2),
            ],
        });
        let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("image"),
            entries: &[
                texture_entry(0),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });

        let base_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("base"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let image_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("image"), bind_group_layouts: &[Some(&layout), Some(&image_layout)], immediate_size: 0 });

        let make = |label: &str, vs: &str, fs: &str, pipeline_layout: &wgpu::PipelineLayout, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], strip: bool, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pipeline_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: wgpu::PrimitiveState {
                    topology: if strip { wgpu::PrimitiveTopology::TriangleStrip } else { wgpu::PrimitiveTopology::TriangleList },
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: SURFACE_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let premul = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let rect_layout = instance_attrs(&RECT_ATTRS, size_of::<RectInst>() as u64);
        let glyph_layout = instance_attrs(&GLYPH_ATTRS, size_of::<GlyphInst>() as u64);
        let image_vb_layout = instance_attrs(&IMAGE_ATTRS, size_of::<ImageInst>() as u64);
        let rect_pipeline = make("rect", "rect_vs", "rect_fs", &base_layout, &[Some(rect_layout)], true, premul);
        let glyph_pipeline = make("glyph", "glyph_vs", "glyph_fs", &base_layout, &[None, Some(glyph_layout)], true, premul);
        let image_pipeline = make("image", "image_vs", "image_fs", &image_pipeline_layout, &[None, None, Some(image_vb_layout)], true, premul);
        let mica_pipeline = make("mica", "mica_vs", "mica_fs", &base_layout, &[], false, None);

        let mask = atlas_texture(device, "mask atlas", MASK_ATLAS_START, wgpu::TextureFormat::R8Unorm);
        let color = atlas_texture(device, "color atlas", COLOR_ATLAS_START, wgpu::TextureFormat::Rgba8Unorm);
        let globals = device.create_buffer(&wgpu::BufferDescriptor { label: Some("globals"), size: size_of::<Globals>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind_group = globals_bind_group(device, &layout, &globals, &mask, &color);
        let image_sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });

        let plate = {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("plate"), source: wgpu::ShaderSource::Wgsl(include_str!("../plate.wgsl").into()) });
            let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plate pass"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size_of::<PlateUniform>() as u64) },
                    count: None,
                }],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("plate"), bind_group_layouts: &[Some(&uniform_layout), Some(&image_layout)], immediate_size: 0 });
            let make = |label: &str, fragment: &str| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState { module: &shader, entry_point: Some("plate_vs"), compilation_options: Default::default(), buffers: &[] },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(fragment), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let stride = device.limits().min_uniform_buffer_offset_alignment.max(size_of::<PlateUniform>() as u32);
            let uniforms = device.create_buffer(&wgpu::BufferDescriptor { label: Some("plate pass"), size: u64::from(stride * PLATE_PASSES), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plate pass"),
                layout: &uniform_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &uniforms, offset: 0, size: wgpu::BufferSize::new(size_of::<PlateUniform>() as u64) }) }],
            });
            PlateRenderer { shrink: make("plate shrink", "shrink_fs"), blur: make("plate blur", "blur_fs"), finish: make("plate finish", "finish_fs"), uniforms, bind_group, stride, scratch: Vec::new(), last_used: None }
        };

        // Room for about 1600 boxes and 8000 glyphs, which a busy window needs; each doubles past what a frame asks for.
        let instances = Instances::new(&gpu);
        Self {
            ranges: Vec::new(),
            rect_pipeline,
            glyph_pipeline,
            image_pipeline,
            mica_pipeline,
            globals,
            globals_now: None,
            globals_layout: layout,
            atlases: std::sync::Mutex::new(GlyphAtlases { mask, color, bind_group }),
            image_layout,
            image_sampler,
            instances,
            kinds: [0; 3],
            images: Vec::new(),
            queued_images: std::collections::HashMap::new(),
            #[cfg(target_os = "macos")]
            surface_keeps: std::collections::HashMap::new(),
            plate,
            still: None,
            gpu,
        }
    }

    /// Uploads one RGBA image, downscaling nothing: the caller decides how large a thumbnail should be.
    pub fn add_image(&mut self, rgba: &[u8], width: u32, height: u32) -> ImageId {
        let slot = self.make_image(rgba, width, height);
        if let Some(free) = self.images.iter().position(Option::is_none) {
            self.images[free] = Some(slot);
            ImageId(free as u32)
        } else {
            self.images.push(Some(slot));
            ImageId(self.images.len() as u32 - 1)
        }
    }

    /// Brings in what views queued since the last frame, and hands back the live passes asked for, to run before it draws.
    fn drain_image_queue(&mut self) -> Vec<PlatePass> {
        let (uploads, blanks, targets, writes, plates, releases) = {
            let mut queue = IMAGE_QUEUE.lock().unwrap_or_else(|p| p.into_inner());
            let Some(queue) = queue.as_mut() else { return Vec::new() };
            #[cfg(target_os = "macos")]
            for (id, frame) in std::mem::take(&mut queue.surfaces) {
                self.show_surface(id, frame);
            }
            (std::mem::take(&mut queue.uploads), std::mem::take(&mut queue.blanks), std::mem::take(&mut queue.targets), std::mem::take(&mut queue.writes), std::mem::take(&mut queue.plates), std::mem::take(&mut queue.releases))
        };
        for (id, rgba, width, height) in uploads {
            let slot = self.make_image(&rgba, width, height);
            self.queued_images.insert(id, slot);
        }
        for (id, width, height) in blanks {
            let slot = self.blank_image(width, height);
            self.queued_images.insert(id, slot);
        }
        for (id, width, height) in targets {
            let slot = self.target_image(width, height);
            self.queued_images.insert(id, slot);
        }
        for write in writes {
            // Released in the meantime, or written past its edge by a size that just changed.
            let Some(image) = self.queued_images.get(&write.id) else { continue };
            let (x, y) = write.origin;
            let (width, height) = write.size;
            let size = image.texture.size();
            let pixels = (*write.pixels).as_ref();
            if x + width > size.width || y + height > size.height || pixels.len() < (width * height * 4) as usize {
                continue;
            }
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &image.texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }
        for id in releases {
            self.queued_images.remove(&id);
            #[cfg(target_os = "macos")]
            if let Some(keep) = self.surface_keeps.remove(&id) {
                self.gpu.queue.on_submitted_work_done(move || drop(keep));
            }
        }
        plates
    }

    /// Wraps the surface in a texture, there being no pixels to move, and shows that. The one before it may still be drawing, so what
    /// holds its memory goes when the work already sent is done.
    #[cfg(target_os = "macos")]
    fn show_surface(&mut self, id: u32, frame: SurfaceFrame) {
        let SurfaceFrame { surface, width, height, keep } = frame;
        // SAFETY: a BGRA surface of this size, which `keep` holds alive for as long as the texture can be drawn
        let Some(texture) = (unsafe { surface_texture(&self.gpu.device, surface, width, height, wgpu::TextureUsages::TEXTURE_BINDING) }) else { return };
        let image = self.image_of(texture);
        self.queued_images.insert(id, image);
        if let Some(old) = self.surface_keeps.insert(id, keep) {
            self.gpu.queue.on_submitted_work_done(move || drop(old));
        }
    }

    fn make_image(&self, rgba: &[u8], width: u32, height: u32) -> GpuImage {
        let image = self.blank_image(width, height);
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &image.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        image
    }

    fn blank_image(&self, width: u32, height: u32) -> GpuImage {
        self.texture_image(width, height, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST)
    }

    fn target_image(&self, width: u32, height: u32) -> GpuImage {
        self.texture_image(width, height, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT)
    }

    fn texture_image(&self, width: u32, height: u32, usage: wgpu::TextureUsages) -> GpuImage {
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("image"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
        });
        self.image_of(texture)
    }

    fn image_of(&self, texture: wgpu::Texture) -> GpuImage {
        let device = &self.gpu.device;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image"),
            layout: &self.image_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&texture.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.image_sampler) },
            ],
        });
        GpuImage { texture, bind_group }
    }

    /// Works the glass out on the GPU: the source down to the plate's size in halves, then a blur each way.
    fn run_plate_passes(&mut self, passes: &[PlatePass], encoder: &mut wgpu::CommandEncoder) {
        if passes.is_empty() {
            if self.plate.last_used.is_some_and(|at| at.elapsed() > PLATE_SCRATCH_KEEPS) {
                self.plate.scratch.clear();
                self.plate.last_used = None;
            }
            return;
        }
        self.plate.last_used = Some(std::time::Instant::now());
        // A step is a texture to draw into, a texture to read and what the shader is told.
        for &PlatePass { source, target, sigma, saturate } in passes {
            let sized = |image: &GpuImage| {
                let size = image.texture.size();
                (size.width, size.height)
            };
            let image_at = |id: ImageId| if id.0 >= QUEUED_IMAGE_BASE { self.queued_images.get(&id.0) } else { self.images.get(id.0 as usize).and_then(Option::as_ref) };
            let (Some(source_image), Some(target_image)) = (image_at(source), image_at(target)) else { continue };
            let target_size = sized(target_image);
            let sizes = shrink_sizes(sized(source_image), target_size);
            let mut needed: Vec<(u32, u32)> = sizes.clone();
            needed.push(target_size);
            self.keep_scratch(&needed);
            let image_at = |id: ImageId| if id.0 >= QUEUED_IMAGE_BASE { self.queued_images.get(&id.0) } else { self.images.get(id.0 as usize).and_then(Option::as_ref) };
            let (Some(source_image), Some(target_image)) = (image_at(source), image_at(target)) else { continue };

            let stride = self.plate.stride;
            let mut uniforms = vec![0u8; (stride * PLATE_PASSES) as usize];
            let mut steps: Vec<(&wgpu::RenderPipeline, &GpuImage, &GpuImage)> = Vec::new();
            let mut used = vec![false; self.plate.scratch.len()];
            let mut take = |size: (u32, u32), scratch: &'_ [GpuImage]| -> Option<usize> {
                let at = (0..scratch.len()).find(|&at| !used[at] && sized(&scratch[at]) == size)?;
                used[at] = true;
                Some(at)
            };
            let mut write = |at: usize, value: PlateUniform| uniforms[at * stride as usize..at * stride as usize + size_of::<PlateUniform>()].copy_from_slice(bytemuck::bytes_of(&value));
            let mut last = source_image;
            let mut complete = true;
            for &size in &sizes {
                let Some(at) = take(size, &self.plate.scratch) else {
                    complete = false;
                    break;
                };
                // One output pixel's width in the source's coordinates, divided among the samples.
                write(steps.len(), PlateUniform { step: [0.5 / size.0.max(1) as f32, 0.5 / size.1.max(1) as f32], sigma: 0.0, saturate: 1.0 });
                steps.push((&self.plate.shrink, last, &self.plate.scratch[at]));
                last = &self.plate.scratch[at];
            }
            let Some(across) = take(target_size, &self.plate.scratch).filter(|_| complete) else { continue };
            let across = &self.plate.scratch[across];
            write(steps.len(), PlateUniform { step: [1.0 / target_size.0.max(1) as f32, 0.0], sigma, saturate: 1.0 });
            steps.push((&self.plate.blur, last, across));
            write(steps.len(), PlateUniform { step: [0.0, 1.0 / target_size.1.max(1) as f32], sigma, saturate });
            steps.push((&self.plate.finish, across, target_image));
            if steps.len() > PLATE_PASSES as usize {
                continue;
            }
            self.gpu.queue.write_buffer(&self.plate.uniforms, 0, &uniforms[..steps.len() * stride as usize]);
            for (index, (pipeline, read, draw)) in steps.into_iter().enumerate() {
                let view = draw.texture.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("plate"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.plate.bind_group, &[index as u32 * stride]);
                pass.set_bind_group(1, &read.bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }

    /// Makes sure there is a texture for every size in `needed`, as many of each as it appears, and that nothing else is kept.
    fn keep_scratch(&mut self, needed: &[(u32, u32)]) {
        let mut wanted = needed.to_vec();
        let mut kept = Vec::with_capacity(needed.len());
        for image in std::mem::take(&mut self.plate.scratch) {
            let size = image.texture.size();
            if let Some(at) = wanted.iter().position(|want| *want == (size.width, size.height)) {
                wanted.swap_remove(at);
                kept.push(image);
            }
        }
        for (width, height) in wanted {
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
            kept.push(self.texture_image(width, height, usage));
        }
        self.plate.scratch = kept;
    }

    pub fn remove_image(&mut self, id: ImageId) {
        if let Some(slot) = self.images.get_mut(id.0 as usize) {
            *slot = None;
        }
    }

    fn upload_atlas(&self, color: bool, up: &AtlasUpload<'_>) {
        let [x, y, w, h] = up.rect;
        if w == 0 || h == 0 {
            return;
        }
        let mut atlases = self.atlases.lock().unwrap_or_else(|p| p.into_inner());
        let atlases = &mut *atlases;
        if (if color { &atlases.color } else { &atlases.mask }).width() != up.stride {
            let device = &self.gpu.device;
            if color {
                atlases.color = atlas_texture(device, "color atlas", up.stride, wgpu::TextureFormat::Rgba8Unorm);
            } else {
                atlases.mask = atlas_texture(device, "mask atlas", up.stride, wgpu::TextureFormat::R8Unorm);
            }
            atlases.bind_group = globals_bind_group(device, &self.globals_layout, &self.globals, &atlases.mask, &atlases.color);
        }
        let texture = if color { &atlases.color } else { &atlases.mask };
        let bpp = up.bytes_per_pixel;
        let start = ((y * up.stride + x) * bpp) as usize;
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
            &up.data[start..],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(up.stride * bpp), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    pub fn upload_mask_atlas(&self, up: &AtlasUpload<'_>) {
        self.upload_atlas(false, up);
    }

    pub fn upload_color_atlas(&self, up: &AtlasUpload<'_>) {
        self.upload_atlas(true, up);
    }

    /// Records and submits one frame into the top left of `target`, `size` of it.
    pub fn render(&mut self, scene: &Scene, theme: &Theme, target: &wgpu::TextureView, size: (u32, u32)) -> wgpu::SubmissionIndex {
        let plate_passes = self.drain_image_queue();
        self.upload_scene(scene, theme, size);
        self.draw_scene(scene, plate_passes, target)
    }

    /// The scene last given to [`Self::render`] once more, over whatever has changed in its images since. Its boxes and text are on the
    /// GPU already, so nothing about them is sent again. `scene` has to be that one, as it was.
    pub fn render_again(&mut self, scene: &Scene, target: &wgpu::TextureView) -> wgpu::SubmissionIndex {
        let plate_passes = self.drain_image_queue();
        self.draw_scene(scene, plate_passes, target)
    }

    /// Keeps a picture of the window as it was last drawn: `scene` and `theme` are what [`Self::render`] was last given, and a still
    /// that was fading over them is in it as far as it had got. [`Self::fade_still`] says how much of it later frames show.
    pub fn keep_still(&mut self, scene: &Scene, theme: &Theme, size: (u32, u32)) {
        let device = &self.gpu.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("still"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SURFACE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let inst = device.create_buffer(&wgpu::BufferDescriptor { label: Some("still"), size: size_of::<ImageInst>() as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let target = texture.create_view(&Default::default());
        self.upload_scene(scene, theme, size);
        self.draw_scene(scene, Vec::new(), &target);
        self.still = Some(Still { image: self.image_of(texture), inst, shows: false });
    }

    /// How much of the still the next frame shows over itself. Nothing lets go of it.
    pub fn fade_still(&mut self, opacity: f32) {
        if opacity <= 0.0 {
            self.still = None;
        }
        let Some(still) = &mut self.still else { return };
        let size = still.image.texture.size();
        let whole = [0.0, 0.0, size.width as f32, size.height as f32];
        let inst = ImageInst { rect: whole, clip: whole, uv: [0.0, 0.0, 1.0, 1.0], radii: [0.0; 4], opacity: [opacity, 0.0, 0.0, 0.0] };
        self.gpu.queue.write_buffer(&still.inst, 0, bytemuck::bytes_of(&inst));
        still.shows = true;
    }

    fn upload_scene(&mut self, scene: &Scene, theme: &Theme, size: (u32, u32)) {
        let gpu = self.gpu.clone();
        let globals = Globals {
            viewport: [size.0 as f32, size.1 as f32],
            text_gamma: theme.text_gamma,
            noise_alpha: theme.noise_alpha,
            mica_base: theme.mica_base.to_linear_f32(),
            mica_tint_a: theme.mica_tint_a.to_linear_f32(),
            mica_tint_b: theme.mica_tint_b.to_linear_f32(),
        };
        if self.globals_now != Some(globals) {
            gpu.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
            self.globals_now = Some(globals);
        }

        let rect_size = size_of::<RectInst>() as u64;
        let glyph_size = size_of::<GlyphInst>() as u64;
        let image_size = size_of::<ImageInst>() as u64;
        let (total_rects, total_glyphs) = scene.counts();
        let total_images: usize = scene.layers.drawn().map(|l| l.images.len()).sum();
        let images_at = total_rects as u64 * rect_size;
        let glyphs_at = images_at + total_images as u64 * image_size;
        let end = glyphs_at + total_glyphs as u64 * glyph_size;
        self.kinds = [images_at, glyphs_at, end];

        self.ranges.clear();
        let (mut r, mut g) = (0u32, 0u32);
        for layer in scene.layers.drawn() {
            let (rects, glyphs) = (r..r + layer.rects.len() as u32, g..g + layer.glyphs.len() as u32);
            (r, g) = (rects.end, glyphs.end);
            self.ranges.push((rects, glyphs));
        }
        let ranges = &self.ranges;
        self.instances.fill(&gpu, end, |put| {
            let mut im = images_at;
            for (layer, (rects, glyphs)) in scene.layers.drawn().zip(ranges) {
                put(u64::from(rects.start) * rect_size, bytemuck::cast_slice(&layer.rects));
                put(glyphs_at + u64::from(glyphs.start) * glyph_size, bytemuck::cast_slice(&layer.glyphs));
                for draw in &layer.images {
                    put(im, bytemuck::bytes_of(&draw.inst));
                    im += image_size;
                }
            }
        });
    }

    fn draw_scene(&mut self, scene: &Scene, plate_passes: Vec<PlatePass>, target: &wgpu::TextureView) -> wgpu::SubmissionIndex {
        let gpu = self.gpu.clone();
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        self.run_plate_passes(&plate_passes, &mut encoder);
        let bind_group = self.atlases.get_mut().unwrap_or_else(|p| p.into_inner()).bind_group.clone();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    // The Mica pass or a surface as large as the window covers every pixel, so the previous contents never need loading.
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(Globals { viewport: [width, height], .. }) = self.globals_now {
                pass.set_viewport(0.0, 0.0, width, height, 0.0, 1.0);
            }
            pass.set_bind_group(0, &bind_group, &[]);
            if !scene.ground_covered {
                pass.set_pipeline(&self.mica_pipeline);
                pass.draw(0..3, 0..1);
            }

            // (a slot a kind, so that they stay put from layer to layer)
            if let Some(now) = &self.instances.current {
                let [images, glyphs, end] = self.kinds;
                for (slot, (from, to)) in [(0, images), (glyphs, end), (images, glyphs)].into_iter().enumerate() {
                    if from < to {
                        pass.set_vertex_buffer(slot as u32, now.buffer.slice(from..to));
                    }
                }
            }
            let mut image_base = 0u32;
            for (i, layer) in scene.layers.drawn().enumerate() {
                let (rects, glyphs) = self.ranges[i].clone();
                if !rects.is_empty() {
                    pass.set_pipeline(&self.rect_pipeline);
                    pass.draw(0..4, rects);
                }
                if !layer.images.is_empty() {
                    pass.set_pipeline(&self.image_pipeline);
                    for (j, draw) in layer.images.iter().enumerate() {
                        let found = if draw.image.0 >= QUEUED_IMAGE_BASE { self.queued_images.get(&draw.image.0) } else { self.images.get(draw.image.0 as usize).and_then(Option::as_ref) };
                        if let Some(image) = found {
                            pass.set_bind_group(1, &image.bind_group, &[]);
                            let k = image_base + j as u32;
                            pass.draw(0..4, k..k + 1);
                        }
                    }
                    image_base += layer.images.len() as u32;
                }
                if !glyphs.is_empty() {
                    pass.set_pipeline(&self.glyph_pipeline);
                    pass.draw(0..4, glyphs);
                }
            }
            if let Some(still) = self.still.as_ref().filter(|still| still.shows) {
                pass.set_pipeline(&self.image_pipeline);
                pass.set_bind_group(1, &still.image.bind_group, &[]);
                pass.set_vertex_buffer(2, still.inst.slice(..));
                pass.draw(0..4, 0..1);
            }
        }
        queue.submit([encoder.finish()])
    }
}
