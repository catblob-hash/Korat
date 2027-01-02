import SwiftUI

/// A line between two things of one part: it fades out at its ends.
struct FadeLine: View {
    var inset: CGFloat = 0
    var body: some View {
        LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: P.divider, location: 0.08), .init(color: P.divider, location: 0.92), .init(color: .clear, location: 1)], startPoint: .leading, endPoint: .trailing)
            .frame(height: 1).padding(.horizontal, inset).accessibilityHidden(true)
    }
}

/// The name over a group of rows.
struct GroupName<Tools: View>: View {
    let name: String
    @ViewBuilder var tools: Tools
    init(_ name: String, @ViewBuilder tools: () -> Tools = { EmptyView() }) {
        self.name = name
        self.tools = tools()
    }
    var body: some View {
        HStack(spacing: 4) {
            Text(name).font(.footnote.weight(.semibold)).foregroundStyle(P.dim)
            Spacer(minLength: 8)
            tools
        }
        .frame(minHeight: 36).padding(.horizontal, 16).accessibilityAddTraits(.isHeader)
    }
}

/// A row of a page: a name, and what it is or what sets it. As high as a finger needs.
struct Line<Value: View>: View {
    let name: String
    @ViewBuilder var value: Value
    init(_ name: String, @ViewBuilder value: () -> Value) {
        self.name = name
        self.value = value()
    }
    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Text(name).foregroundStyle(P.sub).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            value
        }
        .font(.subheadline).frame(minHeight: 46).padding(.horizontal, 16)
    }
}

/// One of a few, picked from a menu.
struct Choice<V: Hashable>: View {
    let name: String
    let all: [(V, String)]
    let now: V
    let set: (V) -> Void
    var body: some View {
        Menu {
            Picker(name, selection: .init(get: { now }, set: { set($0) })) { ForEach(all, id: \.0) { Text($0.1).tag($0.0) } }.pickerStyle(.inline).labelsHidden()
        } label: {
            HStack(spacing: 8) {
                Text(all.first { $0.0 == now }?.1 ?? "").lineLimit(1)
                Image(systemName: "chevron.up.chevron.down").font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
            }
            .frame(minWidth: 140, minHeight: 46, alignment: .trailing).contentShape(.rect)
        }
        .menuOrder(.fixed).buttonStyle(.plain).accessibilityLabel(name)
    }
}

/// A field cut out of the page.
struct Well: ViewModifier {
    var wrong = false
    func body(content: Content) -> some View {
        content
            .background(P.well, in: .rect(cornerRadius: P.corner))
            .overlay { RoundedRectangle(cornerRadius: P.corner).strokeBorder(wrong ? P.red : P.line, lineWidth: 1 / 3) }
    }
}

extension View {
    func well(wrong: Bool = false) -> some View { modifier(Well(wrong: wrong)) }

    /// Notices float over the foot of whatever is in front, and go by themselves: nothing on a page moves for them.
    /// `foot`: how high the bars at the foot are.
    func notices(foot: CGFloat = 12) -> some View { modifier(NoticesOver(foot: foot)) }

    /// A page of the panel over the canvas: a node's own ground.
    func inPanel() -> some View { containerBackground(P.tile, for: .navigation) }

    /// A page of the app's: its ground, its tint.
    func page() -> some View {
        scrollContentBackground(.hidden).background(P.ground).foregroundStyle(P.text).tint(P.solid)
    }
}

private struct NoticesOver: ViewModifier {
    let foot: CGFloat
    func body(content: Content) -> some View {
        content.overlay(alignment: .bottom) {
            VStack(spacing: 8) {
                ForEach(Core.shared.notices) { NoticeLine(notice: $0) }
            }
            .padding(.horizontal, 16).padding(.bottom, foot)
            .animation(.snappy(duration: 0.25), value: Core.shared.notices)
        }
    }
}

private struct NoticeLine: View {
    let notice: Core.Notice
    @State private var whole = false
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            if notice.error { Image(systemName: "exclamationmark.circle.fill").foregroundStyle(P.red) }
            Text(notice.text).lineLimit(whole ? nil : 3).frame(maxWidth: .infinity, alignment: .leading)
        }
        .font(.footnote).foregroundStyle(P.text).padding(.horizontal, 14).padding(.vertical, 11)
        .frame(maxWidth: 440)
        // (solid: it is read over anything)
        .background(P.raise, in: .rect(cornerRadius: 16)).overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(P.line, lineWidth: 1 / 3) }.shadow(color: .black.opacity(0.25), radius: 12, y: 4)
        .contentShape(.rect)
        .onTapGesture { whole.toggle() }
        .contextMenu { Button(T("复制"), systemImage: "doc.on.doc") { UIPasteboard.general.string = notice.text } }
        .gesture(DragGesture(minimumDistance: 12).onEnded { if $0.translation.height > 0 || abs($0.translation.width) > 40 { gone() } })
        .transition(.move(edge: .bottom).combined(with: .opacity))
        .task(id: whole) {
            // (as long as it takes to read; one that was opened stays until it is closed)
            guard !whole else { return }
            let weight = notice.text.unicodeScalars.reduce(0) { $0 + ($1.isASCII ? 1 : 3) }
            try? await Task.sleep(for: .milliseconds(4000 + 45 * min(weight, 300)))
            if !Task.isCancelled { gone() }
        }
        .accessibilityIdentifier(notice.error ? "error" : "notice")
    }

    private func gone() { Core.shared.notices.removeAll { $0.id == notice.id } }
}

/// An icon of the node library's, by its name.
struct NodeIcon: View {
    let name: String
    var size: CGFloat = 18
    var body: some View {
        if let i = Self.of(name, size) { Image(uiImage: i).renderingMode(.template) } else { Image(systemName: "square.dashed").font(.system(size: size * 0.8)) }
    }

    private static var known: [String: UIImage] = [:]

    private static func of(_ name: String, _ size: CGFloat) -> UIImage? {
        let key = "\(name) \(size)"
        if let i = known[key] { return i }
        let px = Int(size * 3)
        var len = 0
        guard let p = name.withCString({ korat_icon($0, UInt32(px), &len) }) else { return nil }
        defer { korat_free(p, len) }
        guard len == px * px, let of = CGDataProvider(data: Data(bytes: p, count: len) as CFData),
              let mask = CGImage(maskWidth: px, height: px, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: px, provider: of, decode: [1, 0], shouldInterpolate: true) else { return nil }
        let i = UIGraphicsImageRenderer(size: CGSize(width: size, height: size)).image { c in
            UIColor.black.setFill()
            c.cgContext.translateBy(x: 0, y: size)
            c.cgContext.scaleBy(x: 1, y: -1)
            c.cgContext.clip(to: CGRect(x: 0, y: 0, width: size, height: size), mask: mask)
            c.fill(CGRect(x: 0, y: 0, width: size, height: size))
        }
        known[key] = i
        return i
    }
}

/// The ball of a slot, in the colour of what goes through it.
struct Dot: View {
    let color: String
    var size: CGFloat = 10
    var body: some View { Circle().fill(Color(hex: color) ?? P.dim).frame(width: size, height: size) }
}

/// Words for a place that has nothing in it.
struct Nothing: View {
    let words: String
    init(_ words: String) { self.words = words }
    var body: some View { Text(words).font(.subheadline).foregroundStyle(P.dim).multilineTextAlignment(.center).frame(maxWidth: .infinity).padding(.vertical, 28).padding(.horizontal, 24) }
}

/// The button that does the main thing of a page.
struct Solid: ButtonStyle {
    /// Along the foot of a page: as wide as it, for a thumb of either hand.
    var wide = false
    @Environment(\.isEnabled) private var on
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.subheadline.weight(.semibold)).foregroundStyle(P.onSolid).padding(.horizontal, 18).frame(maxWidth: wide ? 460 : nil, minHeight: wide ? 50 : 44)
            .background(P.solid.opacity(on ? configuration.isPressed ? 0.8 : 1 : 0.35), in: .capsule)
    }
}

extension ButtonStyle where Self == Solid {
    static var solid: Solid { Solid() }
    static var solidWide: Solid { Solid(wide: true) }
}
