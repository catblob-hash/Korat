import AVFoundation
import CoreGraphics

/// A video's first picture for the core, which has no reader for videos. Called on its threads.
nonisolated func posterOf(_ path: UnsafePointer<CChar>, _ side: UInt32, _ w: UnsafeMutablePointer<UInt32>, _ h: UnsafeMutablePointer<UInt32>) -> UnsafeMutablePointer<UInt8>? {
    let made = AVAssetImageGenerator(asset: AVURLAsset(url: URL(filePath: String(cString: path))))
    made.appliesPreferredTrackTransform = true
    made.maximumSize = CGSize(width: CGFloat(side), height: CGFloat(side))
    let box = Box()
    let wait = DispatchSemaphore(value: 0)
    made.generateCGImageAsynchronously(for: .zero) { image, _, _ in
        box.image = image
        wait.signal()
    }
    guard wait.wait(timeout: .now() + 10) == .success, let image = box.image else { return nil }
    let (iw, ih) = (image.width, image.height)
    guard iw > 0, ih > 0, let px = calloc(iw * ih, 4)?.assumingMemoryBound(to: UInt8.self) else { return nil }
    guard let to = CGContext(data: px, width: iw, height: ih, bitsPerComponent: 8, bytesPerRow: iw * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
        free(px)
        return nil
    }
    to.draw(image, in: CGRect(x: 0, y: 0, width: iw, height: ih))
    for i in stride(from: 3, to: iw * ih * 4, by: 4) { px[i] = 255 }
    (w.pointee, h.pointee) = (UInt32(iw), UInt32(ih))
    return px
}

private nonisolated final class Box: @unchecked Sendable {
    var image: CGImage?
}
