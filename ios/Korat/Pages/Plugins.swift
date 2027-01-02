import SwiftUI

/// The core can open the same panel when an imported workflow needs a plugin.
struct PluginPanel: ViewModifier {
    @State private var core = Core.shared

    func body(content: Content) -> some View {
        content
            .fullScreenCover(isPresented: Binding(get: { core.plugins.id.exists }, set: { if !$0 { core.act("plugins.close") } })) {
                Group {
                    if core.plugins.models.exists { MissingModels() }
                    else { PluginBrowser() }
                }.notices(foot: 64)
            }
            .alert(T("启用插件"), isPresented: Binding(get: { core.plugins.ask.exists }, set: { _ in })) {
                Button(T("不启用"), role: .cancel) { core.act("plugins.answer") }
                Button(T("启用")) { core.act("plugins.answer", ["enable": true]) }
                Button(T("总是启用")) { core.act("plugins.answer", ["enable": true, "always": true]) }
            } message: {
                Text(([core.plugins.ask.text, T("这些网址不在 Korat 的名单里，在它的节点上填的内容会发过去：")] + core.plugins.sites.strings).joined(separator: "\n"))
            }
    }
}

private struct MissingModels: View {
    @State private var core = Core.shared
    private var models: [J] { core.plugins.models.list }

    var body: some View {
        NavigationStack {
            List(models.indices, id: \.self) { i in
                let m = models[i]
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(m.name.text).textSelection(.enabled)
                        if m.here.yes { Image(systemName: "checkmark").foregroundStyle(P.eye) }
                    }
                    if m.bytes.exists {
                        Text([ByteCountFormatter.string(fromByteCount: Int64(m.bytes.int), countStyle: .file), m.licence.text]
                            .filter { !$0.isEmpty }.joined(separator: " · ")).font(.caption).foregroundStyle(P.sub)
                    } else { Text(m.folder.text).font(.caption).foregroundStyle(P.sub) }
                    if let part = m.progress.number { ProgressView(value: part) }
                }.listRowBackground(P.card)
            }
            .scrollContentBackground(.hidden).background(P.ground)
            .navigationTitle(T("缺少模型")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(T("关闭"), systemImage: "xmark") { core.act("plugins.close") }
                }
                if core.plugins.missingPlugins.yes {
                    ToolbarItem(placement: .bottomBar) { Button(T("缺失插件")) { core.act("plugins.missing") } }
                }
                if models.contains(where: { $0.available.yes }) {
                    ToolbarItem(placement: .bottomBar) { Button(T("全部下载")) { core.act("plugins.fetch") } }
                }
            }
        }.tint(P.text)
    }
}

private struct PluginBrowser: View {
    @State private var core = Core.shared
    private var store: J { core.plugins }
    private var selected: J? { store.rows.list.first { $0.id.text == store.selected.text } }

    var body: some View {
        GeometryReader { area in
            let wide = area.size.width >= 760
            NavigationStack {
                HStack(spacing: 0) {
                    if wide {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 12) {
                                scopes
                                Divider()
                                PluginTags(tags: store.tags.list.map { ($0[0].text, $0[1].int) }, active: store.tag.text)
                            }.padding(12)
                        }.frame(width: 176)
                        Divider()
                    }
                    collection(wide: wide)
                    if wide, let row = selected {
                        Divider()
                        PluginDetail(row: row).frame(width: 284)
                    }
                }
                .background(P.ground)
                .navigationTitle(T("插件商店")).navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button(T("关闭"), systemImage: "xmark") { core.act("plugins.close") }
                    }
                    ToolbarItemGroup(placement: .primaryAction) {
                        if store.loading.yes { ProgressView().controlSize(.small) }
                        else { Button(T("刷新"), systemImage: "arrow.clockwise") { core.act("plugins.refresh") } }
                    }
                }
                .navigationDestination(isPresented: Binding(get: { !wide && selected != nil }, set: { if !$0 { core.act("plugins.select") } })) {
                    if let row = selected { PluginDetail(row: row) }
                }
            }
            .tint(P.text)
        }
    }

    private var scopes: some View {
        ForEach(store.pages.list.indices, id: \.self) { index in
            let page = store.pages[index]
            Button {
                core.act("plugins.scope", ["index": index])
            } label: {
                HStack(spacing: 6) {
                    Text(page.label.text)
                    Spacer(minLength: 0)
                    Text("\(page.count.int)").monospacedDigit().foregroundStyle(P.sub)
                }
                .font(.subheadline).padding(10)
                .background(index == store.page.int ? P.raise : P.card, in: .rect(cornerRadius: P.corner))
            }.buttonStyle(.plain)
        }
    }

    private func collection(wide: Bool) -> some View {
        VStack(spacing: 12) {
            if !wide {
                ScrollView(.horizontal) { HStack(spacing: 6) { scopes } }.scrollIndicators(.hidden)
            }
            HStack {
                TextField(T("搜索"), text: Binding(get: { store.query.text }, set: { core.act("plugins.query", ["value": $0]) }))
                    .autocorrectionDisabled().textInputAutocapitalization(.never).padding(10).well()
                Menu {
                    ForEach(store.sorts.strings.indices, id: \.self) { index in
                        Button(store.sorts[index].text, systemImage: index == store.sort.int ? "checkmark" : "") {
                            core.act("plugins.sort", ["index": index])
                        }
                    }
                } label: { Label(store.sorts[store.sort.int].text, systemImage: "arrow.up.arrow.down").font(.footnote) }
            }
            if !wide && !store.tags.list.isEmpty {
                ScrollView(.horizontal) {
                    HStack { ForEach(store.tags.list, id: \.[0].text) { t in PluginTag(name: t[0].text, count: t[1].int, active: store.tag.text) } }
                }.scrollIndicators(.hidden)
            }
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 156), spacing: 12)], spacing: 14) {
                    ForEach(store.rows.list, id: \.id.text) { row in
                        PluginCard(row: row, chosen: row.id == store.selected)
                    }
                }
                .padding(2)
                if !store.loading.yes && store.rows.list.isEmpty {
                    Text(T("没有匹配的插件")).foregroundStyle(P.dim).padding(.top, 40)
                }
            }
            .scrollDismissesKeyboard(.immediately)
            .id(store.page.int)
        }
        .padding(.horizontal, 14).padding(.top, 10)
    }
}

private struct PluginTag: View {
    let name: String
    let count: Int
    let active: String
    var body: some View {
        Button { Core.shared.act("plugins.tag", ["value": active == name ? "" : name]) } label: {
            HStack(spacing: 5) {
                Text(name).lineLimit(1)
                if count > 0 { Text("\(count)").monospacedDigit().foregroundStyle(P.sub) }
            }
            .font(.caption).padding(.horizontal, 10).frame(height: 30)
            .background(active == name ? P.raise : P.card, in: .capsule)
        }.buttonStyle(.plain)
    }
}

private struct PluginTags: View {
    let tags: [(String, Int)]
    let active: String
    var body: some View {
        WrappedTags {
            ForEach(tags.indices, id: \.self) { i in PluginTag(name: tags[i].0, count: tags[i].1, active: active) }
        }
    }
}

private struct WrappedTags: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(proposal.width ?? 0, subviews, nil)
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        _ = arrange(bounds.width, subviews, bounds.origin)
    }
    private func arrange(_ width: CGFloat, _ views: Subviews, _ at: CGPoint?) -> CGSize {
        var x: CGFloat = 0, y: CGFloat = 0, h: CGFloat = 0
        for item in views {
            let size = item.sizeThatFits(.init(width: width, height: nil))
            if x > 0 && x + size.width > width { y += h + 6; x = 0; h = 0 }
            if let at { item.place(at: .init(x: at.x + x, y: at.y + y), proposal: .init(size)) }
            x += size.width + 6
            h = max(h, size.height)
        }
        return .init(width: width, height: y + h)
    }
}

private struct PluginCard: View {
    let row: J
    let chosen: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button { Core.shared.act("plugins.select", ["value": row.id.text]) } label: {
                VStack(alignment: .leading, spacing: 0) {
                    PluginPreview(info: row.image)
                    VStack(alignment: .leading, spacing: 5) {
                        Text(row.title.text).font(.subheadline.weight(.semibold)).lineLimit(2, reservesSpace: true)
                        Text(row.wrong.string ?? row.about.text).font(.caption).foregroundStyle(P.sub).lineLimit(3, reservesSpace: true)
                        HStack {
                            Text(row.author.text).lineLimit(1)
                            Spacer(minLength: 4)
                            Text(row.current.string.flatMap { $0.isEmpty ? nil : $0 } ?? row.latest.text)
                        }.font(.caption2).foregroundStyle(P.dim)
                    }.padding(10)
                }.contentShape(.rect)
            }.buttonStyle(.plain)
            Divider()
            HStack(spacing: 4) {
                if row.downloads.exists {
                    Label(row.downloads.int.formatted(.number.notation(.compactName)), systemImage: "arrow.down.to.line").font(.caption2).foregroundStyle(P.sub)
                }
                Spacer(minLength: 0)
                if row.busy.yes { ProgressView().controlSize(.small) }
                else if row.here.yes && !row.wrong.exists {
                    if row.newer.exists { Image(systemName: "arrow.up.circle.fill").foregroundStyle(P.eye).accessibilityLabel(T("可更新")) }
                    Toggle(T("启用"), isOn: Binding(get: { row.enabled.yes }, set: { on in
                        Core.shared.act(on ? "plugins.enable" : "plugins.disable", ["value": row.id.text])
                    })).labelsHidden().tint(P.eye).controlSize(.small)
                }
            }.padding(.horizontal, 10).frame(height: 44)
        }
        .background(P.card).clipShape(.rect(cornerRadius: P.corner))
        .overlay { if chosen { RoundedRectangle(cornerRadius: P.corner).stroke(P.eye, lineWidth: 2) } }
    }
}

private struct PluginPreview: View {
    let info: J
    @Environment(\.colorScheme) private var theme
    @State private var image: UIImage?
    private var hash: String { theme == .dark ? info.dark.string ?? info.image.text : info.image.text }
    var body: some View {
        Color.clear.aspectRatio(2.15, contentMode: .fit)
            .overlay {
                if info.repo.exists {
                    HStack {
                        if let image { Image(uiImage: image).resizable().scaledToFit().clipShape(Circle()).padding(6) }
                        VStack(alignment: .leading) {
                            Text(info.repo.text).font(.caption.bold()).lineLimit(2)
                            Text([info.platform.text, info.version.text].joined(separator: " · ")).font(.caption2).foregroundStyle(P.dim)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.padding(6)
                } else if let image { Image(uiImage: image).resizable().scaledToFit() }
            }
            .clipped()
            .task(id: hash) {
                image = nil
                let key = hash, dir = Core.folder.path
                guard !key.isEmpty else { return }
                let bytes = await Task.detached(priority: .utility) {
                    var n = 0
                    let ptr = korat_preview(dir, key, &n)
                    defer { korat_free(ptr, n) }
                    return Data(bytes: ptr, count: n)
                }.value
                if !Task.isCancelled { image = UIImage(data: bytes) }
            }
    }
}

private struct PluginDetail: View {
    let row: J
    private var d: J { row.detail }
    @State private var removing = false

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    PluginPreview(info: row.image)
                    Text(row.title.text).font(.title3.bold())
                    if row.here.yes { LabeledContent(T("当前版本"), value: row.current.text) }
                    if !row.author.text.isEmpty { LabeledContent(T("作者"), value: row.author.text) }
                    if !d.licence.text.isEmpty { LabeledContent(T("许可证"), value: d.licence.text) }
                    if let url = URL(string: d.home.text), url.scheme == "https" {
                        Link(destination: url) { Label(T("仓库"), systemImage: "arrow.up.right.square") }
                    }
                    Text(row.wrong.string ?? row.about.text).foregroundStyle(P.sub).textSelection(.enabled)
                    WrappedTags {
                        ForEach(d.tags.strings, id: \.self) { tag in
                            Text(tag).font(.caption).padding(.horizontal, 9).frame(height: 28).background(P.card, in: .capsule)
                        }
                    }
                    if !d.nodes.strings.isEmpty {
                        DisclosureGroup(T("节点") + " (\(d.nodes.strings.count))") {
                            ForEach(d.nodes.strings.indices, id: \.self) { i in
                                Text(d.nodes[i].text).frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                    }
                }.font(.subheadline).padding(16)
            }.id(row.id.text)
            Divider()
            VStack(spacing: 8) {
                picker("仓库源", d.sources.strings, d.source.text, "plugins.source")
                picker("版本", d.versions.strings, d.version.text, "plugins.version")
                HStack {
                    if row.here.yes {
                        Button(T("删除"), role: .destructive) { removing = true }.tint(P.red).buttonStyle(.bordered)
                            .confirmationDialog(row.title.text, isPresented: $removing, titleVisibility: .visible) {
                                Button(T("删除"), role: .destructive) { Core.shared.act("plugins.remove", ["value": row.id.text]) }
                            }
                    }
                    Button {
                        Core.shared.act("plugins.install", ["value": row.id.text, "version": d.version.text, "source": d.source.text])
                    } label: {
                        if row.busy.yes { ProgressView().frame(maxWidth: .infinity) }
                        else { Text(T(row.here.yes ? "更新" : "安装")).frame(maxWidth: .infinity) }
                    }.buttonStyle(.solid).disabled(!d.version.exists || (row.here.yes && !d.update.yes))
                }.disabled(row.busy.yes)
            }.padding(16)
        }.background(P.ground)
    }

    @ViewBuilder private func picker(_ label: String, _ choices: [String], _ value: String, _ action: String) -> some View {
        if !choices.isEmpty {
            LabeledContent(T(label)) {
                Picker(T(label), selection: Binding(get: { value }, set: { Core.shared.act(action, ["value": $0]) })) {
                    ForEach(choices, id: \.self) { s in Text(s).tag(s) }
                }.labelsHidden()
            }.font(.subheadline)
        }
    }
}
