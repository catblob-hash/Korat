import AVKit
import SwiftUI

/// Files over the whole screen, one beside the other: a picture near and far, a video that plays, a model that turns. Pulled down it goes.
struct Viewer: View {
    let viewing: Viewing
    @State private var at: Int
    @State private var bare = false
    @State private var pulled = CGSize.zero
    @State private var near = false
    @State private var sharing: Sharing?
    @State private var core = Core.shared
    @Environment(\.dismiss) private var dismiss

    init(viewing: Viewing) {
        self.viewing = viewing
        _at = State(initialValue: viewing.at)
    }

    private var now: Shown { viewing.files[min(at, viewing.files.count - 1)] }

    var body: some View {
        ZStack {
            Color.black.opacity(1 - min(abs(pulled.height) / 500, 0.6)).ignoresSafeArea()
            TabView(selection: $at) {
                ForEach(Array(viewing.files.enumerated()), id: \.offset) { i, f in
                    Group {
                        // (its neighbours are ready, the others are not there)
                        if abs(i - at) <= 1 { FileView(file: f, shown: i == at, near: $near) { bare.toggle() } } else { Color.clear }
                    }
                    .tag(i)
                }
            }
            .tabViewStyle(.page(indexDisplayMode: .never)).ignoresSafeArea().offset(pulled)
        }
        .overlay(alignment: .top) { if !bare { top } }
        .overlay(alignment: .bottom) { if !bare { foot } }
        .animation(.easeOut(duration: 0.2), value: bare)
        .simultaneousGesture(DragGesture(minimumDistance: 24).onChanged { g in
            guard !near, g.translation.height > abs(g.translation.width) || pulled != .zero else { return }
            pulled = CGSize(width: 0, height: max(g.translation.height, 0))
        }.onEnded { g in
            if pulled.height > 130 || g.predictedEndTranslation.height > 420 && pulled != .zero { dismiss() } else { withAnimation(.snappy) { pulled = .zero } }
        })
        .environment(\.colorScheme, .dark).foregroundStyle(.white).tint(.white)
        .sheet(item: $sharing) { Share(items: $0.urls) }
        .notices().statusBarHidden(bare)
    }

    private var top: some View {
        HStack {
            Round(icon: "xmark", name: "关闭") { dismiss() }.glassEffect(.regular.interactive(), in: .circle).accessibilityIdentifier("close-viewer")
            Spacer()
            if viewing.files.count > 1 { Text("\(at + 1) / \(viewing.files.count)").font(.footnote.monospacedDigit()).padding(.horizontal, 12).frame(height: 32).glassEffect(.regular, in: .capsule) }
        }
        .padding(.horizontal, 12)
    }

    private var foot: some View {
        HStack(spacing: 0) {
            if ["image", "video"].contains(now.kind) { Round(icon: "square.and.arrow.down", name: "存进相册") { Files.toPhotos([now]) } }
            Round(icon: "square.and.arrow.up", name: "分享") { sharing = Sharing(now.path) }
            if core.isOpen {
                Round(icon: "arrow.right.doc.on.clipboard", name: "放进工作流") {
                    core.act("drop", ["paths": [now.path]])
                    dismiss()
                    Shell.shared.enter(core.app.open.u64)
                }
            }
            if core.ask("origin", ["path": now.path]).yes { OpenOrigin(path: now.path) { dismiss() }.labelStyle(.iconOnly).frame(width: 44, height: 44) }
        }
        .foregroundStyle(.white).glassEffect(.regular.interactive(), in: .capsule).padding(.bottom, 8)
    }
}

private struct FileView: View {
    let file: Shown
    let shown: Bool
    @Binding var near: Bool
    let tapped: () -> Void

    var body: some View {
        switch file.kind {
        case "image", "mask": Zoomed(path: file.path, near: $near, tapped: tapped)
        case "video", "audio": Player(url: URL(filePath: file.path), shown: shown)
        case "mesh", "rig", "splat", "motion": Turned(path: file.path, tapped: tapped)
        default: Still(path: file.path, kind: file.kind)
        }
    }
}

/// A picture in a scroll view of the system's: fingers bring it near, a double tap too.
private struct Zoomed: UIViewRepresentable {
    let path: String
    @Binding var near: Bool
    let tapped: () -> Void

    func makeUIView(context: Context) -> Sheet {
        let s = Sheet()
        s.said = { n in if near != n { DispatchQueue.main.async { near = n } } }
        s.tapped = tapped
        s.load(path)
        return s
    }
    func updateUIView(_ s: Sheet, context: Context) { s.tapped = tapped }

    final class Sheet: UIScrollView, UIScrollViewDelegate {
        private let picture = UIImageView()
        var said: (Bool) -> Void = { _ in }
        var tapped: () -> Void = {}

        init() {
            super.init(frame: .zero)
            delegate = self
            maximumZoomScale = 8
            (showsHorizontalScrollIndicator, showsVerticalScrollIndicator) = (false, false)
            contentInsetAdjustmentBehavior = .never
            picture.contentMode = .scaleAspectFit
            picture.layer.minificationFilter = .trilinear
            addSubview(picture)
            let one = UITapGestureRecognizer(target: self, action: #selector(once)), two = UITapGestureRecognizer(target: self, action: #selector(twice))
            two.numberOfTapsRequired = 2
            one.require(toFail: two)
            addGestureRecognizer(one)
            addGestureRecognizer(two)
        }
        required init?(coder: NSCoder) { fatalError() }

        func load(_ path: String) {
            // (at the size of the screen first, whole once it is brought near: up to what a texture may be)
            let side = 2800
            Task {
                picture.image = await Task.detached { Thumbs.picture(path, side) }.value
                setNeedsLayout()
                picture.image = await Task.detached { Thumbs.picture(path, 8192) }.value ?? picture.image
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            if zoomScale == 1 {
                picture.frame = bounds
                contentSize = bounds.size
                if let s = picture.image?.size, s.width > 0, bounds.width > 0 {
                    // (one point a pixel at least)
                    let k = min(bounds.width / s.width, bounds.height / s.height)
                    maximumZoomScale = max(4, 3 / (k * contentScaleFactor))
                }
            }
        }
        func viewForZooming(in s: UIScrollView) -> UIView? { picture }
        func scrollViewDidZoom(_ s: UIScrollView) {
            said(zoomScale > 1.01)
            picture.layer.magnificationFilter = zoomScale > 6 ? .nearest : .linear
        }
        @objc private func once() { tapped() }
        @objc private func twice(_ g: UITapGestureRecognizer) {
            if zoomScale > 1.01 { return setZoomScale(1, animated: true) }
            let p = g.location(in: picture), k = min(maximumZoomScale, 3), size = CGSize(width: bounds.width / k, height: bounds.height / k)
            zoom(to: CGRect(x: p.x - size.width / 2, y: p.y - size.height / 2, width: size.width, height: size.height), animated: true)
        }
    }
}

private struct Player: View {
    let url: URL
    let shown: Bool
    @State private var player: AVPlayer?
    var body: some View {
        VideoPlayer(player: player)
            .onAppear {
                try? AVAudioSession.sharedInstance().setCategory(.playback)
                player = AVPlayer(url: url)
                if shown { player?.play() }
            }
            .onChange(of: shown) { if shown { player?.play() } else { player?.pause() } }
            .onDisappear {
                player?.pause()
                player = nil
            }
    }
}

/// A 3D file, drawn by the core as it is turned.
private struct Turned: View {
    let path: String
    let tapped: () -> Void
    @State private var image: UIImage?
    @State private var turn = CGSize(width: 35, height: 18)
    @State private var from = CGSize(width: 35, height: 18)
    @State private var zoom = 1.0
    @State private var was = 1.0
    @State private var busy = false
    @State private var again = false

    var body: some View {
        ZStack { if let image { Image(uiImage: image).resizable().aspectRatio(contentMode: .fit) } else { ProgressView() } }
            .frame(maxWidth: .infinity, maxHeight: .infinity).contentShape(.rect).onTapGesture(perform: tapped)
            .highPriorityGesture(DragGesture(minimumDistance: 4).onChanged {
                turn = CGSize(width: from.width - $0.translation.width * 0.5, height: min(max(from.height + $0.translation.height * 0.5, -89), 89))
                draw()
            }.onEnded { _ in from = turn })
            .simultaneousGesture(MagnifyGesture().onChanged {
                zoom = min(max(was * $0.magnification, 0.3), 8)
                draw()
            }.onEnded { _ in was = zoom })
            .onAppear(perform: draw)
    }

    /// (One picture at a time: while one is made only the last place asked for is kept.)
    private func draw() {
        guard !busy else { return again = true }
        busy = true
        let (yaw, pitch, z) = (Float(turn.width), Float(turn.height), Float(zoom))
        Task {
            let made = await Task.detached(priority: .userInitiated) { () -> UIImage? in
                var (w, h, len) = (UInt32(0), UInt32(0), 0)
                guard let p = path.withCString({ korat_turned($0, yaw, pitch, z, 900, &w, &h, &len) }) else { return nil }
                defer { korat_free(p, len) }
                guard let of = CGDataProvider(data: Data(bytes: p, count: len) as CFData) else { return nil }
                return CGImage(width: Int(w), height: Int(h), bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: Int(w) * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: of, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
                    .map { UIImage(cgImage: $0) }
            }.value
            image = made ?? image
            busy = false
            if again {
                again = false
                draw()
            }
        }
    }
}

/// What is read or only told of: a page of text, a document's first page, notes.
private struct Still: View {
    let path: String
    let kind: String
    @State private var core = Core.shared
    var body: some View {
        let got = core.looked["see " + path]
        VStack(spacing: 14) {
            if let f = got?.file.string, let i = UIImage(contentsOfFile: f) { Image(uiImage: i).resizable().aspectRatio(contentMode: .fit) }
            if let w = got?.words.string { ScrollView { Text(w).font(.footnote.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) } }
            if got == nil { ProgressView() }
            Text((path as NSString).lastPathComponent).font(.footnote).foregroundStyle(.white.opacity(0.7))
            if let f = got?.facts.string { Text(f).font(.caption).foregroundStyle(.white.opacity(0.5)) }
        }
        .padding(20).padding(.vertical, 60)
        .onAppear { if got == nil { core.ask("look_at", ["path": path, "side": 1400, "asked": "see " + path]) } }
    }
}
