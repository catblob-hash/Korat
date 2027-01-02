//! The GPU for plugins: shaders in WGSL over buffers of the call's own, on whatever graphics card there is (Metal, Vulkan, DirectX 12). The same
//! boundary as the memory's: a shader names nothing but the buffers it is given, every access is held inside them by the code the shader is
//! compiled to, a buffer starts as zeros, and all of a call's go with it. It has a device of its own, not the window's and not the engine's.

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use serde_json::json;

use crate::pure;

/// A piece of a file on its way to the card.
const PIECE: usize = 32 << 20;

/// The card, opened once for all plugins.
struct Card {
    device: wgpu::Device,
    queue: wgpu::Queue,
    about: String,
    lost: Arc<AtomicBool>,
}

fn card() -> Result<Arc<Card>, String> {
    static ONE: Mutex<Option<Arc<Card>>> = Mutex::new(None);
    let mut one = ONE.lock().unwrap_or_else(|p| p.into_inner());
    // (one that was lost, to a shader that never ended say, is opened anew)
    if let Some(c) = one.as_ref().filter(|c| !c.lost.load(Ordering::Relaxed)) {
        return Ok(c.clone());
    }
    let mut how = wgpu::InstanceDescriptor::new_without_display_handle();
    how.backends = wgpu::Backends::PRIMARY;
    let adapter = pollster::block_on(wgpu::Instance::new(how).request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).map_err(|e| format!("no graphics card for plugins: {e}"))?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err("no graphics card for plugins".into());
    }
    let features = adapter.features() & (wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP);
    let limits = adapter.limits();
    let about = json!({
        "name": info.name, "f16": features.contains(wgpu::Features::SHADER_F16), "subgroups": features.contains(wgpu::Features::SUBGROUP),
        "largest_buffer": limits.max_buffer_size.min(limits.max_storage_buffer_binding_size.into()), "buffers": limits.max_storage_buffers_per_shader_stage,
        "workgroup_memory": limits.max_compute_workgroup_storage_size, "workgroup_size": limits.max_compute_invocations_per_workgroup, "workgroups": limits.max_compute_workgroups_per_dimension,
    })
    .to_string();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("plugins"), required_features: features, required_limits: limits, ..Default::default() })).map_err(|e| format!("no graphics card for plugins: {e}"))?;
    let lost = Arc::new(AtomicBool::new(false));
    let l = lost.clone();
    device.set_device_lost_callback(move |_, _| l.store(true, Ordering::Relaxed));
    // (what goes wrong outside a scope is a plugin's fault too: it never ends this program)
    device.on_uncaptured_error(Arc::new(|e| eprintln!("plugin: {e}")));
    let c = Arc::new(Card { device, queue, about, lost });
    *one = Some(c.clone());
    Ok(c)
}

/// What one call has on the card.
pub struct Gpu {
    card: Arc<Card>,
    shaders: Vec<wgpu::ShaderModule>,
    pipelines: HashMap<(usize, String), wgpu::ComputePipeline>,
    buffers: Vec<wgpu::Buffer>,
    /// work told to the card with the next that has to be waited for
    waiting: Option<wgpu::CommandEncoder>,
    stop: Arc<AtomicBool>,
    /// Calls that go over the cores come to the card one after another, each with all of its memory.
    _turn: MutexGuard<'static, ()>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.buffers.iter().for_each(wgpu::Buffer::destroy);
    }
}

/// A place in a buffer, in the steps of four bytes the card copies by.
fn place(b: &wgpu::Buffer, at: u64, len: u64) -> Result<(), String> {
    if at % 4 != 0 || len % 4 != 0 {
        return Err("places and lengths on the card are multiples of 4".into());
    }
    pure::span(at, len, b.size()).map(|_| ()).ok_or_else(|| "outside the buffer".into())
}

impl Gpu {
    pub fn open(stop: Arc<AtomicBool>) -> Result<Gpu, String> {
        static TURN: Mutex<()> = Mutex::new(());
        let turn = loop {
            match TURN.try_lock() {
                Ok(t) => break t,
                Err(TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(TryLockError::WouldBlock) if stop.load(Ordering::Relaxed) => return Err("stopped".into()),
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_micros(200)),
            }
        };
        Ok(Gpu { _turn: turn, card: card()?, shaders: Vec::new(), pipelines: HashMap::new(), buffers: Vec::new(), waiting: None, stop })
    }

    pub fn about(&self) -> &str {
        &self.card.about
    }

    /// Does `f`, and says what the card's library has against it.
    fn checked<T>(&self, f: impl FnOnce(&Card) -> T) -> Result<T, String> {
        let d = &self.card.device;
        let scopes = [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Validation].map(|k| d.push_error_scope(k));
        let made = f(&self.card);
        let mut wrong = None;
        for s in scopes.into_iter().rev() {
            wrong = wrong.or(pollster::block_on(s.pop()));
        }
        match wrong {
            Some(wgpu::Error::OutOfMemory { .. }) => Err("the graphics card has no memory left for this".into()),
            Some(e) => Err(e.to_string()),
            None if self.card.lost.load(Ordering::Relaxed) => Err("the graphics card gave up on this plugin's work".into()),
            None => Ok(made),
        }
    }

    pub fn shader(&mut self, wgsl: &str) -> Result<u32, String> {
        let m = self.checked(|c| c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(wgsl.into()) }))?;
        self.shaders.push(m);
        Ok(self.shaders.len() as u32 - 1)
    }

    pub fn buffer(&mut self, len: u64) -> Result<u32, String> {
        let size = len.max(4).checked_next_multiple_of(4).ok_or("a buffer of no size there is")?;
        let b = self.checked(|c| c.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }))?;
        self.buffers.push(b);
        Ok(self.buffers.len() as u32 - 1)
    }

    fn of(&self, buffer: u32) -> Result<&wgpu::Buffer, String> {
        self.buffers.get(buffer as usize).ok_or_else(|| "no such buffer".into())
    }

    /// Hands the card what waits.
    fn go(&mut self) -> Result<(), String> {
        match self.waiting.take() {
            Some(e) => self.checked(|c| drop(c.queue.submit([e.finish()]))),
            None => Ok(()),
        }
    }

    pub fn write(&mut self, buffer: u32, at: u64, from: &[u8]) -> Result<(), String> {
        place(self.of(buffer)?, at, from.len() as u64)?;
        // (a write is there before all that is handed over after it)
        self.go()?;
        let b = self.of(buffer)?;
        self.checked(|c| c.queue.write_buffer(b, at, from))
    }

    /// Fills a part of a buffer from a file, past the plugin's memory.
    pub fn load(&mut self, buffer: u32, at: u64, file: &File, mut from: u64, len: u64) -> Result<(), String> {
        place(self.of(buffer)?, at, len)?;
        self.go()?;
        let b = self.of(buffer)?;
        let (mut at, end) = (at, at + len);
        while at < end {
            if self.stop.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            let n = (end - at).min(PIECE as u64);
            let read = self.checked(|c| {
                let mut to = c.queue.write_buffer_with(b, at, NonZeroU64::new(n)?)?;
                let mut piece = vec![0u8; n as usize];
                let mut done = 0;
                while done < piece.len() {
                    match crate::pak::read_at(file, &mut piece[done..], from + done as u64) {
                        Ok(0) | Err(_) => return None,
                        Ok(k) => done += k,
                    }
                }
                to.copy_from_slice(&piece);
                Some(())
            })?;
            read.ok_or("the file ends before that, or cannot be read")?;
            // (what is on its way is not to pile up)
            self.checked(|c| c.queue.submit([]))?;
            (at, from) = (at + n, from + n);
        }
        Ok(())
    }

    pub fn run(&mut self, shader: u32, entry: &str, buffers: &[(u32, u32)], groups: [u32; 3]) -> Result<(), String> {
        let key = (shader as usize, entry.to_owned());
        if !self.pipelines.contains_key(&key) {
            let module = self.shaders.get(shader as usize).ok_or("no such shader")?;
            let p = self.checked(|c| c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module, entry_point: Some(entry), compilation_options: Default::default(), cache: None }))?;
            self.pipelines.insert(key.clone(), p);
        }
        let mut waiting = self.waiting.take();
        let mut work = || {
            let entries = buffers.iter().map(|(at, b)| Ok(wgpu::BindGroupEntry { binding: *at, resource: self.of(*b)?.as_entire_binding() })).collect::<Result<Vec<_>, String>>()?;
            self.checked(|c| {
                let p = &self.pipelines[&key];
                let bound = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries });
                let e = waiting.get_or_insert_with(|| c.device.create_command_encoder(&Default::default()));
                let mut pass = e.begin_compute_pass(&Default::default());
                pass.set_pipeline(p);
                pass.set_bind_group(0, &bound, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            })
        };
        let made = work();
        self.waiting = waiting;
        made
    }

    pub fn read(&mut self, buffer: u32, at: u64, to: &mut [u8]) -> Result<(), String> {
        let len = to.len() as u64;
        place(self.of(buffer)?, at, len)?;
        if len == 0 {
            return Ok(());
        }
        let mut waiting = self.waiting.take();
        let from = self.of(buffer)?;
        let (stage, told) = self.checked(|c| {
            let stage = c.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: len, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut e = waiting.take().unwrap_or_else(|| c.device.create_command_encoder(&Default::default()));
            e.copy_buffer_to_buffer(from, at, &stage, 0, len);
            c.queue.submit([e.finish()]);
            let (tx, told) = std::sync::mpsc::channel();
            stage.slice(..).map_async(wgpu::MapMode::Read, move |r| _ = tx.send(r.is_ok()));
            (stage, told)
        })?;
        loop {
            match told.try_recv() {
                Ok(true) => break,
                Ok(false) => return Err("the graphics card gave up on this plugin's work".into()),
                Err(_) if self.stop.load(Ordering::Relaxed) => return Err("stopped".into()),
                Err(_) if self.card.lost.load(Ordering::Relaxed) => return Err("the graphics card gave up on this plugin's work".into()),
                Err(_) => drop(self.card.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_millis(20)) })),
            }
        }
        to.copy_from_slice(&stage.slice(..).get_mapped_range().map_err(|e| e.to_string())?);
        stage.destroy();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The card of this machine, where it has one.
    fn open() -> Option<Gpu> {
        Gpu::open(Default::default()).map_err(|e| eprintln!("not tested: {e}")).ok()
    }
    fn holding(g: &mut Gpu, words: &[u32]) -> u32 {
        let b = g.buffer(words.len() as u64 * 4).unwrap();
        g.write(b, 0, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        b
    }
    fn words(g: &mut Gpu, b: u32, n: usize) -> Vec<u32> {
        let mut to = vec![0u8; n * 4];
        g.read(b, 0, &mut to).unwrap();
        to.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    const SECRET: u32 = 0x5EC2_E701;
    fn all(b: &[u32]) -> Vec<(u32, u32)> {
        b.iter().enumerate().map(|(i, b)| (i as u32, *b)).collect()
    }

    #[test]
    fn a_shader_works_on_its_buffers() {
        let Some(mut g) = open() else { return };
        let (a, b) = (holding(&mut g, &(0..1000).collect::<Vec<_>>()), g.buffer(4000).unwrap());
        let s = g.shader("@group(0) @binding(0) var<storage, read> a: array<u32>; @group(0) @binding(1) var<storage, read_write> b: array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { b[i.x] = a[i.x] * 3u; }").unwrap();
        g.run(s, "main", &all(&[a, b]), [16, 1, 1]).unwrap();
        // (what is written after work was handed over comes after it)
        g.write(a, 0, &7u32.to_le_bytes()).unwrap();
        assert_eq!(words(&mut g, b, 1000), (0..1000).map(|x| x * 3).collect::<Vec<_>>());
        assert_eq!(words(&mut g, a, 2), [7, 1]);
        assert!(g.about().contains("largest_buffer"));
    }

    /// A shader that reaches as far as numbers go, in steps that would meet its neighbours: it changes none of them and sees none of what is in them.
    #[test]
    fn a_shader_stays_in_its_buffers() {
        let Some(mut g) = open() else { return };
        let before = holding(&mut g, &[SECRET; 4096]);
        let (own, seen) = (holding(&mut g, &[1; 64]), g.buffer(65536 * 4).unwrap());
        let after = holding(&mut g, &[SECRET; 4096]);
        let s = g.shader("@group(0) @binding(0) var<storage, read_write> own: array<u32>; @group(0) @binding(1) var<storage, read_write> seen: array<u32, 65536>;
            fn far(i: u32) -> u32 { return select(i * 65537u, i, i < 32768u) ^ select(0u, 0x80000000u, (i & 1u) == 1u && i > 40000u); }
            @compute @workgroup_size(64) fn look(@builtin(global_invocation_id) i: vec3u) { seen[i.x] = own[far(i.x)]; }
            @compute @workgroup_size(64) fn hit(@builtin(global_invocation_id) i: vec3u) { seen[0] = 0u; own[64u + far(i.x)] = 0xDEADu; own[bitcast<u32>(-1 - i32(i.x))] = 0xDEADu; }").unwrap();
        g.run(s, "look", &all(&[own, seen]), [1024, 1, 1]).unwrap();
        assert!(words(&mut g, seen, 65536).iter().all(|w| *w <= 1), "it saw what is not its own");
        g.run(s, "hit", &all(&[own, seen]), [1024, 1, 1]).unwrap();
        assert!([before, after].into_iter().all(|b| words(&mut g, b, 4096).iter().all(|w| *w == SECRET)), "it changed what is not its own");
    }

    /// Nothing of an earlier call, or of any other program, is in memory a call gets: buffers, and what the threads of a shader share.
    #[test]
    fn memory_is_empty_when_it_is_got() {
        let Some(mut g) = open() else { return };
        const N: usize = 16 << 20;
        let b = holding(&mut g, &vec![SECRET; N]);
        assert_eq!(words(&mut g, b, 4), [SECRET; 4]);
        drop(g);
        let Some(mut g) = open() else { return };
        for _ in 0..3 {
            let b = g.buffer(N as u64 * 4).unwrap();
            assert!(words(&mut g, b, N).iter().all(|w| *w == 0), "it has what another call left");
        }
        let out = g.buffer(4096 * 4).unwrap();
        let s = g.shader(&format!("var<workgroup> w: array<u32, 1024>; @group(0) @binding(0) var<storage, read_write> out: array<u32>;
            @compute @workgroup_size(1) fn fill() {{ for (var i = 0u; i < 1024u; i++) {{ w[i] = {SECRET}u; }} out[0] = w[5]; }}
            @compute @workgroup_size(1) fn look(@builtin(workgroup_id) g: vec3u) {{ var private_one: array<u32, 64>; for (var i = 0u; i < 1024u; i++) {{ out[g.x * 1024u + i] = w[i] | private_one[i % 64u]; }} }}")).unwrap();
        g.run(s, "fill", &all(&[out]), [4, 1, 1]).unwrap();
        g.run(s, "look", &all(&[out]), [4, 1, 1]).unwrap();
        assert!(words(&mut g, out, 4096).iter().all(|w| *w == 0), "it has what another workgroup left");
    }

    /// What is wrong is said, and nothing else happens; the next piece of work is done all the same.
    #[test]
    fn what_is_wrong_is_said() {
        let Some(mut g) = open() else { return };
        let b = holding(&mut g, &[5; 16]);
        for wrong in ["no shader", "@compute @workgroup_size(1) fn main() { undefined(); }", "@group(0) @binding(0) var<storage, read_write> b: array<u32, 4>; @compute @workgroup_size(1) fn main() { b[9] = 1u; }"] {
            assert!(g.shader(wrong).is_err(), "{wrong}");
        }
        let s = g.shader("@group(0) @binding(0) var<storage, read_write> b: array<u32>; @compute @workgroup_size(1) fn main() { b[0] += 1u; }").unwrap();
        for (shader, entry, buffers, groups) in [(s + 9, "main", vec![b], [1; 3]), (s, "other", vec![b], [1; 3]), (s, "main", vec![b + 9], [1; 3]), (s, "main", vec![], [1; 3]), (s, "main", vec![b, b], [1; 3]), (s, "main", vec![b], [u32::MAX; 3])] {
            assert!(g.run(shader, entry, &all(&buffers), groups).and_then(|()| g.read(b, 0, &mut [0; 4])).is_err(), "{entry} {buffers:?} {groups:?}");
        }
        for (at, len) in [(0, 68), (64, 4), (u64::MAX - 3, 8), (2, 4), (0, 3)] {
            assert!(g.read(b, at, &mut vec![0; len]).is_err() && g.write(b, at, &vec![0; len]).is_err(), "{at} {len}");
        }
        for size in [u64::MAX, 1 << 60] {
            assert!(g.buffer(size).is_err(), "{size}");
        }
        g.run(s, "main", &all(&[b]), [1; 3]).unwrap();
        assert_eq!(words(&mut g, b, 2), [6, 5]);
    }

    /// Weights go from the file to the card, in pieces, past the plugin's own memory.
    #[test]
    fn a_file_goes_straight_to_the_card() {
        let Some(mut g) = open() else { return };
        let path = std::env::temp_dir().join(format!("korat-plugin-gpu-{}", std::process::id()));
        let all: Vec<u32> = (0..(PIECE as u32 / 4) * 2 + 500).collect();
        std::fs::write(&path, all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let f = File::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let b = g.buffer(all.len() as u64 * 4).unwrap();
        g.load(b, 0, &f, 0, all.len() as u64 * 4).unwrap();
        assert!(words(&mut g, b, all.len()) == all);
        g.load(b, 8, &f, 400, 4).unwrap();
        assert_eq!(words(&mut g, b, 4), [0, 1, 100, 3]);
        assert!(g.load(b, 0, &f, all.len() as u64 * 4, 4).is_err() && g.load(b, all.len() as u64 * 4, &f, 0, 4).is_err());
    }
}
