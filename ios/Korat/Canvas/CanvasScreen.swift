import SwiftUI

/// What is open over the canvas: one thing at a time, from the foot on a phone, at the side where there is room.
enum Panel: Equatable {
    case node
    /// Nodes to add: at a place, or for the wire that waits.
    case add(at: CGPoint?, wire: Bool)
    case queue
}

/// The state of the canvas's screen that is only its own.
@Observable
final class Desk {
    static let shared = Desk()
    var panel: Panel?
    /// The option touched on the node: the panel goes to it.
    var key = ""
    var many = false { didSet { CanvasView.shared.many = many } }
    /// What the viewer goes through, and where it begins.
    var viewing: Viewing?
    /// The end of the last run was seen, or put away.
    var seen: UInt64 = 0
    var renaming: (id: UInt64, title: String)?
}

struct Viewing: Identifiable {
    let id = UUID()
    let files: [Shown]
    var at = 0
}

nonisolated struct Shown: Hashable {
    let path: String
    let kind: String
}

struct CanvasHost: UIViewRepresentable {
    func makeUIView(context: Context) -> CanvasView { CanvasView.shared }
    func updateUIView(_ v: CanvasView, context: Context) {}
}

struct CanvasScreen: View {
    @State private var core = Core.shared
    @State private var desk = Desk.shared
    @Environment(\.horizontalSizeClass) private var across
    @State private var detent = PresentationDetent.medium
    @State private var foot: CGFloat = 0
    @State private var top: CGFloat = 0

    private var wide: Bool { across == .regular }

    var body: some View {
        GeometryReader { all in
            ZStack {
                CanvasHost().ignoresSafeArea()
                if core.canvas.fresh.yes { waiting }
                if core.canvas.empty.yes, !core.canvas.fresh.yes { Nothing(T("点 + 添加第一个节点")).allowsHitTesting(false) }
                VStack(spacing: 8) {
                    TopBar().onGeometryChange(for: CGFloat.self) { $0.frame(in: .global).maxY } action: { top = $0; cover(all.size, all.safeAreaInsets) }
                    LinkLine()
                    Trail()
                    Spacer(minLength: 0)
                    foots
                }
                .padding(.horizontal, 12).padding(.bottom, 4)
                .frame(maxWidth: .infinity)
                .padding(.trailing, wide && desk.panel != nil ? 380 : 0)
            }
            .overlay(alignment: .trailing) {
                if wide, desk.panel != nil {
                    PanelContent().frame(width: 368).background(P.tile).clipShape(.rect(cornerRadius: 22)).overlay { RoundedRectangle(cornerRadius: 22).strokeBorder(P.line, lineWidth: 1 / 3) }.padding(.trailing, 12).padding(.vertical, 8)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .animation(.snappy(duration: 0.28), value: wide ? desk.panel : nil)
            // (what is typed is typed in a panel: nothing here makes way for its keyboard)
            .ignoresSafeArea(.keyboard)
            .onAppear { cover(all.size, all.safeAreaInsets) }
            // (once it is known what covers it)
            .onChange(of: "\(core.tabs.on.u64) \(core.canvas.fresh.yes) \(core.canvas.empty.yes) \(top > 0)", initial: true) {
                guard top > 0 else { return }
                DispatchQueue.main.async { CanvasView.shared.comesUp() }
            }
            .onChange(of: detent) { cover(all.size, all.safeAreaInsets) }
            .onChange(of: desk.panel) { old, new in
                if new == nil || old == nil { detent = new == .queue ? .medium : .medium }
                cover(all.size, all.safeAreaInsets)
                if new == nil { core.act("saved") }
            }
        }
        .sheet(isPresented: .init(get: { !wide && desk.panel != nil }, set: { if !$0 { desk.panel = nil } })) {
            PanelContent()
                .presentationDetents([.height(148), .medium, .large], selection: $detent)
                // (the canvas over it goes on: another node is one tap away)
                .presentationBackgroundInteraction(.enabled(upThrough: .medium))
                .presentationContentInteraction(.scrolls)
                .presentationDragIndicator(.visible)
                // (a node's own ground: the panel is the node, near)
                .presentationBackground(P.tile)
                .presentationCornerRadius(24)
                .notices()
        }
        .fullScreenCover(item: $desk.viewing) { Viewer(viewing: $0) }
        .alert(T("重命名"), isPresented: .init(get: { desk.renaming != nil }, set: { if !$0 { desk.renaming = nil } })) {
            TextField(T("名称"), text: .init(get: { desk.renaming?.title ?? "" }, set: { desk.renaming?.title = $0 }))
            Button(T("取消"), role: .cancel) {}
            Button(T("完成")) { if let r = desk.renaming { core.act("rename", ["id": r.id, "title": r.title]) } }
        }
        .onAppear { CanvasView.shared.told = answer }
        .onChange(of: core.tabs.on.u64) {
            desk.panel = nil
            desk.many = false
        }
        .statusBarHidden(false)
    }

    /// How much of the canvas is seen: what is brought into sight goes there.
    private func cover(_ size: CGSize, _ safe: EdgeInsets) {
        let whole = size.height + safe.top + safe.bottom
        let panel: CGFloat = wide || desk.panel == nil ? 0 : detent == .medium ? whole * 0.5 : detent == .large ? whole * 0.5 : 148
        core.ask("covered", ["top": max(top, 60), "foot": max(panel, 76 + safe.bottom), "side": wide && desk.panel != nil ? 380 : 0])
    }

    @ViewBuilder private var foots: some View {
        if core.canvas.waits.exists {
            WaitsBar()
        } else if desk.many {
            ManyBar()
        } else {
            RunStrip()
            BottomBar()
        }
    }

    private var waiting: some View {
        Group {
            if ["setup", "down"].contains(core.link.how.text) { Nothing(T("连上这个实例的服务端后显示工作流")) }
        }
        .allowsHitTesting(false)
    }

    // MARK: fingers

    private func answer(_ t: CanvasView.Told) {
        switch t {
        case .moved: break
        case .tapped(let what): tapped(what)
        case .newNode: desk.panel = .add(at: nil, wire: true)
        case .menu(let what, let at): menu(what, at)
        }
    }

    private func tapped(_ what: J) {
        guard !desk.many else { return }
        switch what.on.string {
        case "node", "pack", "group":
            // (a picture that is there to be looked at is looked at)
            if let k = what.cell.number, !core.node.loads.exists, !core.node.shown.list.isEmpty {
                let files = core.node.shown.list.compactMap { s in s.file.string.map { Shown(path: $0, kind: s.kind.text) } }
                if !files.isEmpty {
                    desk.viewing = Viewing(files: files, at: min(Int(k), files.count - 1))
                    return
                }
            }
            desk.key = what.key.text
            desk.panel = .node
            let id = what.id.u64
            // (once the panel is known to be there: what it covers is not in sight)
            DispatchQueue.main.async { CanvasView.shared.bringIn(id) }
        case "ground": if desk.panel != nil { desk.panel = nil }
        default: break
        }
    }

    private func menu(_ what: J, _ at: CGPoint) {
        let v = CanvasView.shared
        let act = { (title: String, icon: String, off: Bool, run: @escaping () -> Void) in UIAction(title: T(title), image: UIImage(systemName: icon), attributes: off ? .disabled : []) { _ in run() } }
        if what.on.string == "io" {
            return v.show(UIMenu(children: [act("移除接口", "xmark", false) { core.act("unexpose", ["out": what.out.yes, "k": what.k.int]) }]), at: at)
        }
        if what.on.string == "ground" {
            let first = UIMenu(options: .displayInline, children: [
                act("添加节点", "plus", false) { desk.panel = .add(at: at, wire: false) },
                act("粘贴", "doc.on.clipboard", !UIPasteboard.general.hasStrings && !UIPasteboard.general.hasImages) { Clip.paste(at: at) },
                act("添加分组", "rectangle.dashed", false) { core.act("add_group", ["x": at.x, "y": at.y]) },
            ])
            let second = UIMenu(options: .displayInline, children: [
                act("选择多个", "checkmark.circle", core.canvas.empty.yes) { desk.many = true },
                act("适应窗口", "arrow.up.left.and.arrow.down.right", core.canvas.empty.yes) { v.showAll() },
            ])
            return v.show(UIMenu(children: [first, second]), at: at)
        }
        v.show(UIMenu(children: NodeMenu.of(core.canvas.chosen.ids.list.map(\.u64))), at: at)
    }
}

/// What can be done with what is chosen: the menu of a node held, and of its panel.
enum NodeMenu {
    static func of(_ ids: [UInt64]) -> [UIMenuElement] {
        let core = Core.shared, desk = Desk.shared, n = core.node, chosen = core.canvas.chosen
        let act = { (title: String, icon: String, run: @escaping () -> Void) in UIAction(title: T(title), image: UIImage(systemName: icon)) { _ in run() } }
        let one = ids.count == 1 ? ids[0] : nil
        var groups: [[UIMenuElement]] = [[], [], [], []]
        if let one, n.kind.string == "node", !n.bypassed.yes {
            if n.ends.yes { groups[0].append(act("运行这条分支", "play") { core.act("run", ["ids": [one], "count": 1]) }) }
            groups[0].append(act("重新运行", "arrow.clockwise") { core.act("run", ["ids": [one], "anew": one, "count": 1]) })
        } else if one == nil, chosen.runs.yes {
            groups[0].append(act("运行选中的分支", "play") { core.act("run_chosen") })
        }
        if let one, n.kind.string == "pack" {
            groups[0].append(act("打开", "arrow.up.left.and.arrow.down.right") {
                core.act("open_pack", ["id": one])
                CanvasView.shared.showAll()
            })
            groups[0].append(act("展开子图", "square.on.square.dashed") { core.act("unpack", ["id": one]) })
        }
        if let one, n.kind.string == "group" {
            groups[0].append(act("选中组内节点", "checkmark.circle") {
                core.act("members", ["id": one])
                desk.many = true
            })
            groups[0].append(act("适应节点", "viewfinder") { core.act("fit_group", ["id": one]) })
        }
        if chosen.bypassed.exists { groups[1].append(act(chosen.bypassed.yes ? "取消忽略" : "忽略", "arrow.uturn.right") { core.act("bypass", ["ids": ids]) }) }
        if n.kind.string != "group" { groups[1].append(act(chosen.collapsed.yes ? "展开" : "折叠", chosen.collapsed.yes ? "chevron.down" : "chevron.right") { core.act("collapse", ["ids": ids, "on": !chosen.collapsed.yes]) }) }
        if let one { groups[1].append(act("重命名", "pencil") { desk.renaming = (one, n.title.text) }) }
        if !desk.many { groups[2].append(act("选择多个", "checkmark.circle") { desk.many = true }) }
        groups[2].append(act("复制", "doc.on.doc") { Clip.copy() })
        groups[2].append(act("创建副本", "plus.square.on.square") { core.act("duplicate") })
        if n.kind.string != "group" { groups[2].append(act("转换为子图", "shippingbox") { core.act("pack") }) }
        groups[2].append(act("创建分组", "rectangle.dashed") { core.act("group") })
        let away = { (title: String, inside: Bool) in
            UIAction(title: T(title), image: UIImage(systemName: "trash"), attributes: .destructive) { _ in
                core.act("remove", ["ids": ids, "inside": inside])
                desk.panel = nil
            }
        }
        groups[3].append(away(n.kind.string == "group" ? "删除分组" : "删除", false))
        if n.kind.string == "group" { groups[3].append(away("删除分组和节点", true)) }
        return groups.filter { !$0.isEmpty }.map { UIMenu(options: .displayInline, children: $0) }
    }
}
