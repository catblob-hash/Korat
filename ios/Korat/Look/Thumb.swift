import AVFoundation
import ImageIO
import SwiftUI

/// Small pictures of files: read at the size they are shown at, never whole, off the main thread, and kept while there is room.
actor Thumbs {
    static let shared = Thumbs()

    nonisolated(unsafe) private static let kept: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.totalCostLimit = 96 << 20
        return c
    }()

    private var under: [String: Task<UIImage?, Never>] = [:]

    nonisolated static func key(_ path: String, _ side: Int) -> String {
        // (a file written anew under its name is another one)
        let at = (try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return "\(path) \(side) \(at)"
    }

    nonisolated static func known(_ key: String) -> UIImage? { kept.object(forKey: key as NSString) }

    func of(_ path: String, kind: String, side: Int, key: String) async -> UIImage? {
        if let i = Self.known(key) { return i }
        if let t = under[key] { return await t.value }
        let t = Task.detached(priority: .userInitiated) { () -> UIImage? in
            switch kind {
            case "image", "mask": Self.picture(path, side)
            case "video": await Self.film(path, side)
            default: nil
            }
        }
        under[key] = t
        let i = await t.value
        under[key] = nil
        if let i { Self.kept.setObject(i, forKey: key as NSString, cost: Int(i.size.width * i.size.height * i.scale * i.scale) * 4) }
        return i
    }

    nonisolated static func picture(_ path: String, _ side: Int) -> UIImage? {
        guard let s = CGImageSourceCreateWithURL(URL(filePath: path) as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else { return nil }
        let how = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceShouldCacheImmediately: true, kCGImageSourceThumbnailMaxPixelSize: side] as CFDictionary
        return CGImageSourceCreateThumbnailAtIndex(s, 0, how).map { UIImage(cgImage: $0) }
    }

    nonisolated private static func film(_ path: String, _ side: Int) async -> UIImage? {
        let g = AVAssetImageGenerator(asset: AVURLAsset(url: URL(filePath: path)))
        g.appliesPreferredTrackTransform = true
        g.maximumSize = CGSize(width: side, height: side)
        return (try? await g.image(at: .zero).image).map { UIImage(cgImage: $0) }
    }
}

/// A file as a small picture; one that has none (a sound, a document) as what it is.
struct Thumb: View {
    let path: String
    let kind: String
    /// Its longer side in points.
    var side: CGFloat = 120
    var fill = true

    @State private var image: UIImage?
    @Environment(\.displayScale) private var scale

    var body: some View {
        ZStack {
            if let image {
                Image(uiImage: image).resizable().aspectRatio(contentMode: fill ? .fill : .fit)
            } else if !drawn {
                VStack(spacing: 6) {
                    Image(systemName: Self.symbol(kind)).font(.system(size: min(side * 0.26, 34))).foregroundStyle(P.dim)
                    if side > 80 { Text((path as NSString).pathExtension.uppercased()).font(.caption2).foregroundStyle(P.dim) }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .bottomTrailing) {
            if kind == "video", image != nil { Image(systemName: "play.fill").font(.caption2).foregroundStyle(.white).shadow(radius: 2).padding(6) }
        }
        .task(id: path) {
            let px = Int(side * scale)
            if drawn {
                let key = Thumbs.key(path, px)
                image = Thumbs.known(key)
                if image == nil { image = await Thumbs.shared.of(path, kind: kind, side: px, key: key) }
            } else if Self.looked.contains(kind) {
                // (only the core draws these)
                let asked = "thumb \(path) \(px)"
                if !Core.shared.looked.keys.contains(asked) { Core.shared.ask("look_at", ["path": path, "side": px, "asked": asked]) }
                for _ in 0..<100 where !Core.shared.looked.keys.contains(asked) { try? await Task.sleep(for: .milliseconds(80)) }
                if let f = Core.shared.looked[asked]?.file.string { image = await Thumbs.shared.of(f, kind: "image", side: px, key: Thumbs.key(f, px)) }
            }
        }
    }

    private var drawn: Bool { ["image", "mask", "video"].contains(kind) }
    static let looked: Set = ["mesh", "rig", "splat", "motion", "midi", "audio", "file"]

    static func symbol(_ kind: String) -> String {
        switch kind {
        case "image", "mask": "photo"
        case "video": "film"
        case "audio": "waveform"
        case "midi": "pianokeys"
        case "mesh", "rig", "splat": "cube"
        case "motion": "figure.walk.motion"
        default: "doc"
        }
    }
}

/// What a run shows of itself: its step's picture, or what a job made, out of the core's memory.
struct JobPicture: View {
    let job: J
    var side: CGFloat = 44
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            if let image { Image(uiImage: image).resizable().aspectRatio(contentMode: .fill) }
        }
        .frame(width: side, height: side)
        .task(id: job.pic.int) { image = Self.of(job.job.u64, side * 3) ?? image }
    }

    static func of(_ job: UInt64, _ side: CGFloat) -> UIImage? {
        var (w, h, len) = (UInt32(0), UInt32(0), 0)
        guard let p = korat_picture(job, UInt32(side), &w, &h, &len) else { return nil }
        defer { korat_free(p, len) }
        guard let data = CGDataProvider(data: Data(bytes: p, count: len) as CFData) else { return nil }
        return CGImage(width: Int(w), height: Int(h), bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: Int(w) * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: data, decode: nil, shouldInterpolate: true, intent: .defaultIntent).map { UIImage(cgImage: $0) }
    }
}
