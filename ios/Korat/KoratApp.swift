import SwiftUI

@main
struct KoratApp: App {
    @UIApplicationDelegateAdaptor private var delegate: Delegate
    @Environment(\.scenePhase) private var phase

    init() { Core.shared.start() }

    var body: some Scene {
        WindowGroup {
            RootView().onAppear {
                #if DEBUG
                Script.run()
                #endif
            }
            #if DEBUG
            .overlay(alignment: .topLeading) { if !Script.Told.shared.slots.isEmpty { Text(Script.Told.shared.slots).font(.system(size: 1)).opacity(0.02).allowsHitTesting(false).accessibilityIdentifier("slots") } }
            #endif
            .onOpenURL { url in
                guard let own = Files.taken(url) else { return }
                Shell.shared.opened(own)
            }
        }
        .onChange(of: phase) { was, now in
            if now == .background { Work.shared.away() }
            if now == .active, was != .active { Work.shared.back() }
        }
    }
}

final class Delegate: NSObject, UIApplicationDelegate {
    func applicationWillTerminate(_ application: UIApplication) { Core.shared.ask("flush") }
}

/// Where the interface is: which page, and whether the open instance's canvas lies over it.
@Observable
final class Shell {
    static let shared = Shell()

    enum Tab: Hashable { case instances, assets, settings }

    var tab = Tab.instances
    var onCanvas = false
    var instances = NavigationPath()
    var settings = NavigationPath()
    /// The backend's log is read.
    var log = false
    /// Files that came from another app, to be put somewhere.
    var coming: URL?

    /// Into an instance's workflows; `tab`: which.
    func enter(_ id: UInt64, tab: UInt64? = nil) {
        let core = Core.shared
        if core.app.open.u64 != id { core.act("open", ["id": id]) }
        if let tab { core.act("tab", ["id": tab]) }
        if core.tabs.all.list.isEmpty { core.act("new_tab") }
        Desk.shared.panel = nil
        withAnimation(.snappy(duration: 0.32)) { onCanvas = true }
    }

    func leaveCanvas() {
        Desk.shared.panel = nil
        Desk.shared.many = false
        Core.shared.act("forget")
        withAnimation(.snappy(duration: 0.32)) { onCanvas = false }
    }

    /// The page of a provider's keys.
    func provider(_ id: String) {
        leaveCanvas()
        tab = .settings
        settings = NavigationPath([SettingsPage.providers] + (id.isEmpty ? [] : [SettingsPage.provider(id)]))
    }

    /// A file another app handed over: into the open workflow, else into the assets.
    func opened(_ url: URL) {
        let core = Core.shared
        if onCanvas { core.act("drop", ["paths": [url.path]]) } else if url.pathExtension == "json" { core.act("import_workflow", ["path": url.path]) } else {
            core.act("add_asset", ["path": url.path])
            tab = .assets
        }
    }
}

struct RootView: View {
    @State private var core = Core.shared
    @State private var shell = Shell.shared

    var body: some View {
        ZStack {
            TabView(selection: $shell.tab) {
                Tab(T("实例"), systemImage: "server.rack", value: .instances) { InstancesPage() }
                Tab(T("资产"), systemImage: "photo.on.rectangle.angled", value: .assets) { AssetsPage() }
                Tab(T("设置"), systemImage: "gearshape", value: .settings) { SettingsRoot() }
            }
            .tabViewStyle(.sidebarAdaptable)
            // (the open workflow is one tap away from every page, with how its run goes)
            .tabViewBottomAccessory(isEnabled: core.isOpen && !shell.onCanvas) { Accessory() }
            .tabBarMinimizeBehavior(.onScrollDown)
            .accessibilityHidden(shell.onCanvas)
            if shell.onCanvas {
                CanvasScreen().background(P.ground).transition(.move(edge: .trailing)).zIndex(1)
            }
        }
        .notices(foot: shell.onCanvas ? (RunStrip.shown ? 132 : 60) : core.isOpen ? 122 : 66)
        .preferredColorScheme(core.app.theme.string == "light" ? .light : core.app.theme.string == "dark" ? .dark : nil)
        .tint(P.text)
        .modifier(PluginPanel())
        .sheet(isPresented: $shell.log) { LogPage() }
        .onChange(of: core.isOpen) { if !core.isOpen { shell.onCanvas = false } }
        .onChange(of: core.app.speaks.text) {}
        .id(core.speaks)
    }
}

/// The open instance over the tab bar: a tap goes back into it.
private struct Accessory: View {
    @State private var core = Core.shared
    var body: some View {
        let run = core.queue.runs[0]
        Button { Shell.shared.enter(core.app.open.u64) } label: {
            HStack(spacing: 10) {
                if run.exists {
                    ZStack { if run.pic.exists { JobPicture(job: run.pic, side: 30) } else { ProgressView().controlSize(.small).tint(P.eye) } }.frame(width: 30, height: 30).clipShape(.rect(cornerRadius: 7))
                    Text(run.node.text).foregroundStyle(P.eye).lineLimit(1)
                    Spacer(minLength: 0)
                    ProgressView(value: run.part.number ?? 0).tint(P.eye).frame(width: 70)
                } else {
                    Light(instance: core.openInstance)
                    Text(core.openInstance.name.text).lineLimit(1)
                    Spacer(minLength: 0)
                    Text(core.tabs.all.list.first { $0.id.u64 == core.tabs.on.u64 }?.title.text ?? "").foregroundStyle(P.dim).lineLimit(1)
                }
            }
            .font(.footnote.weight(.medium)).foregroundStyle(P.text).padding(.horizontal, 14).frame(maxHeight: .infinity).contentShape(.rect)
        }
        .buttonStyle(.plain).accessibilityIdentifier("back-into")
    }
}

/// How an instance is: lit while it is open, and in the colour of what is the matter with it.
struct Light: View {
    let instance: J
    @State private var core = Core.shared
    var body: some View { Circle().fill(color).frame(width: 9, height: 9).accessibilityLabel(T(instance.open.yes ? "已打开" : "未打开")) }
    private var color: Color {
        guard instance.open.yes else { return P.track }
        switch core.link.how.string {
        case "online": return P.eye
        case "setup": return P.amber
        case "down": return P.red
        default: return P.dim
        }
    }
}

/// What is wrong with the open instance's backend, the end of its log, and trying again.
struct LogPage: View {
    @State private var core = Core.shared
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if let w = core.link.words.string, !w.isEmpty { Text(w).font(.subheadline).textSelection(.enabled) }
                    if let log = core.link.log.string { Text(log).font(.caption2.monospaced()).foregroundStyle(P.sub).textSelection(.enabled) }
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(16)
            }
            .page().navigationTitle(core.openInstance.name.text).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button(T("关闭")) { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button(T("重新连接")) {
                        core.act("connect")
                        dismiss()
                    }
                }
            }
            .onAppear { if core.link.log.string == nil, core.openInstance.mode.string == "ssh" { core.act("log") } }
        }
    }
}
