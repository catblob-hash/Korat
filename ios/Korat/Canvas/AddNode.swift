import SwiftUI

/// The kinds of node there are, by their categories, with a search over them. For a wire that waits, those that take it.
struct AddNode: View {
    let at: CGPoint?
    let wire: Bool
    @State private var core = Core.shared
    @State private var all: [J] = []
    @State private var found: [J] = []
    @State private var q = ""
    @State private var cat = ""
    @FocusState private var typing: Bool

    private var cats: [String] {
        var seen = Set<String>()
        return all.map(\.cat.text).filter { seen.insert($0).inserted }
    }

    var body: some View {
        let some = q.isEmpty ? cat.isEmpty ? all : all.filter { $0.cat.text == cat } : found
        ScrollView {
            LazyVStack(spacing: 0, pinnedViews: .sectionHeaders) {
                if q.isEmpty, !wire {
                    ForEach(cat.isEmpty ? cats : [cat], id: \.self) { c in
                        Section { ForEach(some.filter { $0.cat.text == c }, id: \.key.text) { row($0) } } header: { GroupName(c).background(P.tile) }
                    }
                } else {
                    ForEach(some, id: \.key.text) { row($0) }
                }
                if some.isEmpty { Nothing(T("没有这样的节点")) }
            }
            .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.immediately)
        .foregroundStyle(P.text)
        .safeAreaInset(edge: .top, spacing: 0) { head }
        .toolbar(.hidden, for: .navigationBar)
        .onChange(of: core.app.library.text, initial: true) { all = core.ask("kinds", ["wire": wire]).list }
        .onChange(of: q) { found = q.isEmpty ? [] : core.ask("kinds", ["q": q, "wire": wire]).list }
        .onDisappear { if wire, Desk.shared.panel == nil { core.act("forget") } }
    }

    private var head: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").foregroundStyle(P.dim)
                TextField(T("搜索节点"), text: $q).focused($typing).autocorrectionDisabled().submitLabel(.done).onSubmit { if let first = found.first { add(first) } }.accessibilityIdentifier("search")
                if !q.isEmpty { Button { q = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(P.dim) }.buttonStyle(.plain).accessibilityLabel(T("清除")) }
            }
            .font(.subheadline).padding(.horizontal, 12).frame(height: 42).well().padding(.horizontal, 16)
            if q.isEmpty, cats.count > 1 {
                ScrollView(.horizontal) {
                    HStack(spacing: 6) {
                        chip(T("全部"), "")
                        ForEach(cats, id: \.self) { chip($0, $0) }
                    }
                    .padding(.horizontal, 16)
                }
                .scrollIndicators(.hidden)
            }
        }
        .padding(.top, 18).padding(.bottom, 8).background(P.tile).overlay(alignment: .bottom) { P.divider.frame(height: 1 / 3) }
    }

    private func chip(_ name: String, _ to: String) -> some View {
        Button { cat = to } label: { Text(name).font(.footnote.weight(.medium)).padding(.horizontal, 12).frame(height: 32).foregroundStyle(cat == to ? P.onSolid : P.sub).background(cat == to ? P.solid : P.well, in: .capsule) }.buttonStyle(.plain)
    }

    private func row(_ k: J) -> some View {
        Button { add(k) } label: {
            HStack(spacing: 12) {
                NodeIcon(name: k.icon.text, size: 20).foregroundStyle(Color(hex: k.color.text) ?? P.dim).frame(width: 24)
                VStack(alignment: .leading, spacing: 2) {
                    Text(k.title.text).font(.subheadline)
                    if let a = k.about.string, !a.isEmpty { Text(a).font(.caption).foregroundStyle(P.dim).lineLimit(1).multilineTextAlignment(.leading) }
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 16).padding(.vertical, 9).frame(minHeight: 50).contentShape(.rect)
        }
        .buttonStyle(.plain).accessibilityIdentifier("kind-" + k.key.text)
    }

    private func add(_ k: J) {
        var with: [String: Any] = ["key": k.key.text, "wire": wire]
        if let at { (with["x"], with["y"]) = (at.x, at.y) }
        let id = core.act("add", with).u64
        Touch.ticked()
        guard id != 0 else { return }
        // (its panel follows: a new node is there to be set)
        Desk.shared.panel = .node
        DispatchQueue.main.async { CanvasView.shared.bringIn(id) }
    }
}
