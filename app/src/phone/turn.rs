//! A refresh of the screen, as `CAMetalDisplayLink` hands it over: with the picture to draw into. Asking the layer for one (what wgpu's surface does) waits until
//! the screen gives one back, on the main thread, for most of every frame: the fingers and all of the interface around the canvas waited with it.

#[cfg(target_os = "ios")]
mod metal {
    use objc2_now::rc::Retained;
    use objc2_now::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDrawable, MTLTexture, MTLTextureType};
    use objc2_quartz_core::CAMetalDrawable;
    use std::ffi::c_void;
    use wgpu::hal::{CopyExtent, api::Metal, metal};

    pub struct Turn(Retained<ProtocolObject<dyn CAMetalDrawable>>);

    impl Turn {
        /// # Safety
        /// `p` is a `CAMetalDrawable`, or null.
        pub unsafe fn of(p: *mut c_void) -> Option<Turn> {
            // SAFETY: as said above
            unsafe { Retained::retain(p.cast()) }.map(Turn)
        }

        pub fn size(&self) -> (u32, u32) {
            let t = self.0.texture();
            (t.width() as u32, t.height() as u32)
        }

        pub fn texture(&self, gpu: &fluent::gpu::Gpu) -> wgpu::Texture {
            let (width, height) = self.size();
            let format = fluent::gpu::SURFACE_FORMAT;
            // SAFETY: the layer's pictures are what it was configured to give: this format, one layer, one level
            unsafe {
                let raw = metal::Device::texture_from_raw(self.0.texture(), format, MTLTextureType::Type2D, 1, 1, CopyExtent { width, height, depth: 1 }, None);
                gpu.device.create_texture_from_hal::<Metal>(
                    raw,
                    &wgpu::TextureDescriptor {
                        label: Some("the screen"),
                        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    },
                    wgpu::TextureUses::UNINITIALIZED,
                )
            }
        }

        /// Shown once what was given to the graphics card before this is drawn.
        pub fn present(self, gpu: &fluent::gpu::Gpu) {
            // SAFETY: the queue is only given one more buffer
            let Some(queue) = (unsafe { gpu.queue.as_hal::<Metal>() }) else { return };
            let Some(buffer) = queue.as_raw().commandBuffer() else { return };
            let drawable: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(&*self.0);
            buffer.presentDrawable(drawable);
            buffer.commit();
        }
    }
}

#[cfg(target_os = "ios")]
pub use metal::Turn;

/// Where the core is only tried out (a Mac, the tests) there is no screen.
#[cfg(not(target_os = "ios"))]
pub enum Turn {}

#[cfg(not(target_os = "ios"))]
impl Turn {
    /// # Safety
    /// None is needed.
    pub unsafe fn of(_: *mut std::ffi::c_void) -> Option<Turn> {
        None
    }
    pub fn size(&self) -> (u32, u32) {
        match *self {}
    }
    pub fn texture(&self, _: &fluent::gpu::Gpu) -> wgpu::Texture {
        match *self {}
    }
    pub fn present(self, _: &fluent::gpu::Gpu) {
        match self {}
    }
}
