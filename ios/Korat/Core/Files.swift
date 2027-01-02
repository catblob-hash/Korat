import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Files on their way into the app: each is copied into a folder of its own first, as what another app or the photo library hands over is only lent.
enum Files {
    static func types(_ kind: String) -> [UTType] {
        switch kind {
        case "image": [.image, .pdf]
        case "video": [.movie]
        case "audio": [.audio]
        case "mesh": [.usdz, .usd, .threeDContent, .data]
        default: [.data]
        }
    }

    nonisolated static func own(_ url: URL) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "in/\(UUID().uuidString.prefix(8))", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let to = dir.appending(path: url.lastPathComponent)
        try FileManager.default.copyItem(at: url, to: to)
        return to
    }

    /// A file picked in the system's dialog.
    static func taken(_ url: URL) -> URL? {
        let lent = url.startAccessingSecurityScopedResource()
        defer { if lent { url.stopAccessingSecurityScopedResource() } }
        do { return try own(url) } catch {
            Core.shared.say(error.localizedDescription, error: true)
            return nil
        }
    }

    /// Into the photo library, or said why not.
    static func toPhotos(_ files: [Shown]) {
        Task {
            let s = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
            guard s == .authorized || s == .limited else { return Core.shared.say(T("没有存进相册的权限：在系统设置里打开"), error: true) }
            // (the library calls this on a queue of its own)
            let put: @Sendable () -> Void = {
                for f in files { _ = f.kind == "video" ? PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: URL(filePath: f.path)) : PHAssetChangeRequest.creationRequestForAssetFromImage(atFileURL: URL(filePath: f.path)) }
            }
            do {
                try await PHPhotoLibrary.shared().performChanges(put)
                Touch.done()
                Core.shared.say(T("已存进相册"))
            } catch { Core.shared.say(error.localizedDescription, error: true) }
        }
    }
}

/// What the photo library gives, as the file it is there (a HEIC stays one: the core reads it).
nonisolated struct PickedFile: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { PickedFile(url: try Files.own($0.file)) }
        FileRepresentation(importedContentType: .image) { PickedFile(url: try Files.own($0.file)) }
    }
}

struct Share: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController { UIActivityViewController(activityItems: items, applicationActivities: nil) }
    func updateUIViewController(_ c: UIActivityViewController, context: Context) {}
}

nonisolated extension URL: @retroactive Identifiable { public var id: String { absoluteString } }

struct Camera: UIViewControllerRepresentable {
    let done: (URL?) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let c = UIImagePickerController()
        c.sourceType = UIImagePickerController.isSourceTypeAvailable(.camera) ? .camera : .photoLibrary
        c.delegate = context.coordinator
        return c
    }
    func updateUIViewController(_ c: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Hears { Hears(self) }

    final class Hears: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let of: Camera
        init(_ of: Camera) { self.of = of }
        func imagePickerController(_ p: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            let f = DateFormatter()
            f.dateFormat = "yyyyMMdd_HHmmss"
            let to = FileManager.default.temporaryDirectory.appending(path: "photo_\(f.string(from: .now)).jpg")
            if let i = info[.originalImage] as? UIImage, let d = i.jpegData(compressionQuality: 0.95), (try? d.write(to: to)) != nil { of.done(to) }
            of.dismiss()
        }
        func imagePickerControllerDidCancel(_ p: UIImagePickerController) { of.dismiss() }
    }
}
