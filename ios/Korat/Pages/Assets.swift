import PhotosUI
import SwiftUI

/// What every instance uses: the files made and put in, the saved workflows, the models of the open instance.
struct AssetsPage: View {
    enum Part: String, CaseIterable { case media = "媒体", workflows = "工作流", models = "模型" }
    @State private var part = Part.media

    var body: some View {
        NavigationStack {
            Group {
                switch part {
                case .media: MediaGrid()
                case .workflows: Workflows()
                case .models: Models()
                }
            }
            .page()
            .toolbar { ToolbarItem(placement: .principal) { Picker("", selection: $part) { ForEach(Part.allCases, id: \.self) { Text(T($0.rawValue)).tag($0) } }.pickerStyle(.segmented).frame(maxWidth: 260) } }
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

/// The files, the newest first: a tap looks at one, a hold has the rest.
private struct MediaGrid: View {
    @State private var core = Core.shared
    @State private var all: [Asset] = []
    @State private var kind = ""
    @State private var choosing = false
    @State private var chosen: Set<String> = []
    @State private var viewing: Viewing?
    @State private var sharing: Sharing?
    @State private var deleting: [Asset] = []
    @State private var photos: [PhotosPickerItem] = []
    @State private var picking = false
    @State private var files = false

    static let kinds = [("", "全部"), ("image", "图像"), ("video", "视频"), ("audio", "音频"), ("mesh", "3D"), ("file", "其他")]

    var body: some View {
        let some = kind.isEmpty ? all : all.filter { $0.loads == kind }
        ScrollView {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 112, maximum: 200), spacing: 2)], spacing: 2) {
                ForEach(some) { a in cell(a, some) }
            }
            if some.isEmpty { Nothing(T("还没有文件")) }
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    ForEach(Self.kinds, id: \.0) { k in
                        Button { kind = k.0 } label: { Text(T(k.1)).font(.footnote.weight(.medium)).padding(.horizontal, 12).frame(height: 32).foregroundStyle(kind == k.0 ? P.onSolid : P.sub).background(kind == k.0 ? P.solid : P.well, in: .capsule) }.buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16).padding(.vertical, 8)
            }
            .scrollIndicators(.hidden)
        }
        .safeAreaInset(edge: .bottom) {
            if choosing {
                HStack {
                    Button(T("分享"), systemImage: "square.and.arrow.up") { sharing = Sharing(some.filter { chosen.contains($0.id) }) }
                    Spacer()
                    Text(T("已选 {} 个", chosen.count)).font(.footnote).foregroundStyle(P.sub)
                    Spacer()
                    Button(T("删除"), systemImage: "trash", role: .destructive) { deleting = some.filter { chosen.contains($0.id) } }.tint(P.red)
                }
                .labelStyle(.iconOnly).disabled(chosen.isEmpty).padding(.horizontal, 20).frame(height: 50).glassEffect(.regular, in: .capsule).padding(.horizontal, 16)
            }
        }
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Button(T(choosing ? "完成" : "选择")) {
                    choosing.toggle()
                    chosen = []
                }
                .disabled(all.isEmpty)
            }
            ToolbarItem(placement: .topBarTrailing) {
                Menu(T("添加"), systemImage: "plus") {
                    Button(T("相册"), systemImage: "photo.on.rectangle") { picking = true }
                    Button(T("文件"), systemImage: "folder") { files = true }
                }
            }
        }
        .photosPicker(isPresented: $picking, selection: $photos, maxSelectionCount: 20, matching: .any(of: [.images, .videos]), preferredItemEncoding: .current)
        .fileImporter(isPresented: $files, allowedContentTypes: [.data], allowsMultipleSelection: true) { r in if case .success(let u) = r { u.compactMap(Files.taken).forEach { core.ask("add_asset", ["path": $0.path]) }; core.tick() } }
        .onChange(of: photos) {
            let some = photos
            photos = []
            Task {
                for p in some { if let f = try? await p.loadTransferable(type: PickedFile.self) { core.ask("add_asset", ["path": f.url.path]) } }
                core.tick()
            }
        }
        .onChange(of: core.app.files.int, initial: true) { all = core.ask("assets").list.map(Asset.init) }
        .fullScreenCover(item: $viewing) { Viewer(viewing: $0) }
        .sheet(item: $sharing) { Share(items: $0.urls) }
        .confirmationDialog(T("删除 {} 个文件？", deleting.count), isPresented: .init(get: { !deleting.isEmpty }, set: { if !$0 { deleting = [] } }), titleVisibility: .visible) {
            Button(T("删除"), role: .destructive) {
                core.act("delete_assets", ["paths": deleting.map(\.path)])
                (chosen, choosing) = ([], false)
            }
        }
    }

    private func cell(_ a: Asset, _ some: [Asset]) -> some View {
        Color.clear.aspectRatio(1, contentMode: .fit)
            .overlay { Thumb(path: a.path, kind: a.kind, side: 200) }.background(P.well).clipped().contentShape(.rect)
            .overlay(alignment: .topTrailing) { if choosing { Image(systemName: chosen.contains(a.id) ? "checkmark.circle.fill" : "circle").font(.title3).foregroundStyle(chosen.contains(a.id) ? P.onSolid : .white, P.solid).shadow(radius: 2).padding(6) } }
            .onTapGesture {
                if choosing { if chosen.remove(a.id) == nil { chosen.insert(a.id) } } else { viewing = Viewing(files: some.map { Shown(path: $0.path, kind: $0.kind) }, at: some.firstIndex(of: a) ?? 0) }
            }
            .contextMenu { if !choosing { AssetMenu(asset: a, share: { sharing = Sharing([a]) }, delete: { deleting = [a] }) } }
            .accessibilityElement().accessibilityLabel(a.name).accessibilityAddTraits(.isButton)
    }
}

struct Asset: Identifiable, Hashable {
    let path: String, value: String, name: String, kind: String, loads: String, at: Double, made: Bool
    var id: String { path }
    init(_ j: J) { (path, value, name, kind, loads, at, made) = (j.path.text, j.value.text, j.name.text, j.kind.text, j.loads.text, j.at.number ?? 0, j.made.yes) }
}

struct Sharing: Identifiable {
    let id = UUID()
    let urls: [URL]
    init(_ a: [Asset]) { urls = a.map { URL(filePath: $0.path) } }
    init(_ path: String) { urls = [URL(filePath: path)] }
}

private struct AssetMenu: View {
    let asset: Asset
    let share: () -> Void
    let delete: () -> Void
    @State private var core = Core.shared
    var body: some View {
        if ["image", "video"].contains(asset.kind) { Button(T("存进相册"), systemImage: "square.and.arrow.down") { Files.toPhotos([Shown(path: asset.path, kind: asset.kind)]) } }
        Button(T("分享"), systemImage: "square.and.arrow.up", action: share)
        if core.isOpen {
            Button(T("放进工作流"), systemImage: "arrow.right.doc.on.clipboard") {
                core.act("drop", ["paths": [asset.path]])
                Shell.shared.enter(core.app.open.u64)
            }
        }
        if core.ask("origin", ["path": asset.path]).yes { OpenOrigin(path: asset.path) }
        Button(T("删除"), systemImage: "trash", role: .destructive, action: delete)
    }
}

/// The workflow a file was made with, opened in the open instance, else in the only one, else in one picked.
struct OpenOrigin: View {
    let path: String
    var before: () -> Void = {}
    @State private var core = Core.shared
    var body: some View { IntoInstance(name: T("打开工作流"), icon: "point.3.connected.trianglepath.dotted") { id in
        before()
        core.act("open_origin", ["path": path, "instance": id])
        Shell.shared.enter(id)
    } }
}

/// Something that opens in an instance: in the open one, in the only one, or in one picked from a menu.
struct IntoInstance: View {
    let name: String
    let icon: String
    let go: (UInt64) -> Void
    @State private var core = Core.shared
    var body: some View {
        let all = core.instances.list
        if let one = core.app.open.exists ? core.app.open.u64 : all.count == 1 ? all[0].id.u64 : nil { Button(name, systemImage: icon) { go(one) } } else if !all.isEmpty {
            Menu(name, systemImage: icon) { ForEach(all, id: \.id.u64) { i in Button(i.name.text) { go(i.id.u64) } } }
        }
    }
}

private struct Workflows: View {
    @State private var core = Core.shared
    @State private var all: [String] = []
    @State private var q = ""
    @State private var renaming: String?
    @State private var typed = ""
    @State private var deleting: String?
    @State private var importing = false
    @State private var sharing: Sharing?

    var body: some View {
        let some = all.filter { q.isEmpty || $0.localizedCaseInsensitiveContains(q) }
        let folders = Dictionary(grouping: some) { ($0 as NSString).deletingLastPathComponent }
        ScrollView {
            LazyVStack(spacing: 0) {
                ForEach(folders.keys.sorted(), id: \.self) { f in
                    if !f.isEmpty { GroupName(f) }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 158), spacing: 10)], spacing: 10) {
                        ForEach(folders[f] ?? [], id: \.self) { n in
                            Menu {
                                IntoInstance(name: T("打开"), icon: "arrow.right") { id in
                                    core.act("open_workflow", ["instance": id, "name": n])
                                    Shell.shared.enter(id)
                                }
                                Button(T("分享…"), systemImage: "square.and.arrow.up") { if let u = core.ask("export", ["name": n]).string { sharing = Sharing(u) } }
                                Button(T("重命名"), systemImage: "pencil") { (renaming, typed) = (n, n) }
                                Button(T("创建副本"), systemImage: "plus.square.on.square") { core.act("copy_workflow", ["name": n]) }
                                Button(T("删除"), systemImage: "trash", role: .destructive) { deleting = n }
                            } label: { WorkflowCard(title: (n as NSString).lastPathComponent, thumb: ["name": n]) } primaryAction: { open(n) }.buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 16).padding(.vertical, 6)
                }
                if all.isEmpty { Nothing(T("没有保存的工作流")) }
            }
            .padding(.bottom, 24)
        }
        .searchable(text: $q, prompt: T("搜索"))
        .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(T("导入工作流文件"), systemImage: "plus") { importing = true } } }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.json]) { r in if case .success(let u) = r, let own = Files.taken(u) { core.act("import_workflow", ["path": own.path]) } }
        .onChange(of: core.app.workflows.int, initial: true) { all = core.ask("workflows").strings }
        .sheet(item: $sharing) { Share(items: $0.urls) }
        .alert(T("重命名"), isPresented: .init(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField(T("名称"), text: $typed)
            Button(T("取消"), role: .cancel) {}
            Button(T("完成")) { if let r = renaming { core.act("rename_workflow", ["name": r, "to": typed]) } }
        }
        .confirmationDialog(deleting ?? "", isPresented: .init(get: { deleting != nil }, set: { if !$0 { deleting = nil } }), titleVisibility: .visible) { Button(T("删除"), role: .destructive) { if let d = deleting { core.act("delete_workflow", ["name": d]) } } }
    }

    private func open(_ n: String) {
        let all = core.instances.list
        guard let id = core.app.open.exists ? core.app.open.u64 : all.count == 1 ? all[0].id.u64 : nil else {
            return core.say(T(all.isEmpty ? "先新建一个实例" : "按住工作流，选一个实例打开"))
        }
        core.act("open_workflow", ["instance": id, "name": n])
        Shell.shared.enter(id)
    }
}

/// The model files the open instance's backend lists.
private struct Models: View {
    @State private var core = Core.shared
    @State private var all = J.none
    @State private var q = ""
    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                if !core.isOpen { Nothing(T("打开一个实例后显示它的模型")) } else if !all.known.yes, !core.link.reading.yes, core.link.how.string == "online" { Nothing(T("无法读取模型列表")) }
                ForEach(all.lists.list, id: \.name.text) { l in
                    let files = l.files.list.filter { q.isEmpty || $0.name.text.localizedCaseInsensitiveContains(q) || $0.about.text.localizedCaseInsensitiveContains(q) }
                    if !files.isEmpty { GroupName(l.name.text) }
                    ForEach(files, id: \.name.text) { f in
                        VStack(alignment: .leading, spacing: 3) {
                            Text(f.name.text).font(.subheadline)
                            HStack {
                                Text(f.about.text).foregroundStyle(f.wrong.yes ? P.red : P.dim)
                                Spacer()
                                if let b = f.bytes.number { Text(Int64(b).formatted(.byteCount(style: .file))).foregroundStyle(P.dim) }
                            }
                            .font(.caption)
                        }
                        .padding(.horizontal, 16).padding(.vertical, 9).textSelection(.enabled)
                        FadeLine(inset: 16)
                    }
                }
            }
            .padding(.bottom, 24)
        }
        .searchable(text: $q, prompt: T("搜索"))
        .refreshable { core.act("read_models") }
        .onChange(of: core.link.models.int, initial: true) { all = core.ask("models") }
        .onAppear { if core.link.how.string == "online", !all.known.yes { core.act("read_models") } }
    }
}

/// A loader's file picked among the assets.
struct AssetPick: View {
    let id: UInt64
    let kind: String
    @State private var all: [Asset] = []
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        ScrollView {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), spacing: 2)], spacing: 2) {
                ForEach(all) { a in
                    Color.clear.aspectRatio(1, contentMode: .fit).overlay { Thumb(path: a.path, kind: a.kind, side: 160) }.background(P.well).clipped().contentShape(.rect)
                        .onTapGesture {
                            Core.shared.act("choose_file", ["id": id, "value": a.value])
                            dismiss()
                        }
                        .accessibilityElement().accessibilityLabel(a.name).accessibilityAddTraits(.isButton)
                }
            }
            if all.isEmpty { Nothing(T("还没有文件")) }
        }
        .navigationTitle(T("资产")).navigationBarTitleDisplayMode(.inline).inPanel()
        .onAppear { all = Core.shared.ask("assets").list.map(Asset.init).filter { $0.loads == kind || kind == "file" } }
    }
}
