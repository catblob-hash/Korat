import SwiftUI

/// The runs of all of the instance's workflows: what runs first, then what waits, then what ended. Each that is not over has a stop of its own.
struct QueuePanel: View {
    @State private var core = Core.shared

    var body: some View {
        let q = core.queue
        ScrollView {
            LazyVStack(spacing: 0) {
                if q.runs.list.isEmpty, q.waits.list.isEmpty, q.over.list.isEmpty { Nothing(T("队列为空")) }
                ForEach(q.runs.list, id: \.no.int) { r in
                    HStack(spacing: 12) {
                        ZStack { if r.pic.exists { JobPicture(job: r.pic, side: 48) } else { ProgressView().controlSize(.small).tint(P.eye) } }.frame(width: 48, height: 48).background(P.well).clipShape(.rect(cornerRadius: 9))
                        VStack(alignment: .leading, spacing: 5) {
                            name(r)
                            HStack(spacing: 6) {
                                Text(r.node.text).foregroundStyle(P.eye).lineLimit(1)
                                Spacer(minLength: 0)
                                Text(r.step.exists ? "\(r.step[0].int)/\(r.step[1].int)" : "\(r.at.int + 1)/\(r.of.int)").foregroundStyle(P.sub)
                                Clock(since: r.since.number ?? 0)
                            }
                            .font(.caption.monospacedDigit())
                            ProgressView(value: r.part.number ?? 0).tint(P.eye)
                        }
                        stop(r)
                    }
                    .padding(.leading, 16).padding(.trailing, 6).padding(.vertical, 10)
                    FadeLine(inset: 16)
                }
                ForEach(q.waits.list, id: \.no.int) { r in
                    HStack(spacing: 12) {
                        Image(systemName: "clock").foregroundStyle(P.dim).frame(width: 48)
                        name(r)
                        Spacer(minLength: 0)
                        stop(r)
                    }
                    .padding(.leading, 16).padding(.trailing, 6).frame(minHeight: 52)
                    FadeLine(inset: 16)
                }
                ForEach(q.over.list, id: \.ended.int) { over($0) }
            }
            .padding(.bottom, 24)
        }
        .foregroundStyle(P.text).navigationTitle(T("任务队列")).navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                if !q.waits.list.isEmpty { Button(T("清空排队中的任务"), systemImage: "text.badge.xmark") { core.act("clear_waits") } }
                if !q.over.list.isEmpty { Button(T("清除已结束的任务"), systemImage: "trash") { core.act("clear_over") } }
            }
        }
    }

    private func name(_ r: J) -> some View {
        HStack(spacing: 6) {
            Text("#\(r.no.int)").fontWeight(.semibold)
            if core.tabs.all.list.count > 1 { Text(r.title.text).foregroundStyle(P.sub).lineLimit(1) }
            if let l = r.label.string { Text(l).foregroundStyle(P.sub).lineLimit(1) }
        }
        .font(.footnote)
    }

    private func stop(_ r: J) -> some View {
        Round(icon: "stop.fill", name: "停止") { core.act("withdraw", ["tab": r.tab.u64, "no": r.no.int]) }.accessibilityIdentifier("stop")
    }

    @ViewBuilder private func over(_ r: J) -> some View {
        let made = r.made.list.compactMap { m in m.file.string.map { Shown(path: $0, kind: m.kind.text) } }
        let row = HStack(spacing: 12) {
            ZStack {
                if let f = made.first { Thumb(path: f.path, kind: f.kind, side: 48) } else { Image(systemName: r.ok.yes ? "checkmark" : r.stopped.yes ? "stop.circle" : "exclamationmark.triangle").foregroundStyle(r.ok.yes || r.stopped.yes ? P.dim : P.red) }
            }
            .frame(width: 48, height: 48).background(made.isEmpty ? .clear : P.well).clipShape(.rect(cornerRadius: 9))
            VStack(alignment: .leading, spacing: 3) {
                name(r)
                Text(r.words.text).font(.caption).foregroundStyle(r.wrong.exists ? P.red : P.dim).lineLimit(2).multilineTextAlignment(.leading)
            }
            Spacer(minLength: 0)
            if made.count > 1 { Text("\(made.count)").font(.caption.monospacedDigit()).foregroundStyle(P.dim) }
        }
        .padding(.horizontal, 16).padding(.vertical, 8).contentShape(.rect)
        if r.wrong.exists {
            NavigationLink { WrongPage(run: r) } label: { row }.buttonStyle(.plain)
        } else {
            Button { if !made.isEmpty { Desk.shared.viewing = Viewing(files: made) } } label: { row }.buttonStyle(.plain)
        }
        FadeLine(inset: 16)
    }
}

/// All that was said of a run that failed, with the way to its node.
private struct WrongPage: View {
    let run: J
    var body: some View {
        ScrollView { Text(run.wrong.why.text).font(.subheadline).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(16) }
            .foregroundStyle(P.text).navigationTitle(run.wrong.name.text).navigationBarTitleDisplayMode(.inline).inPanel()
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(T("复制"), systemImage: "doc.on.doc") { UIPasteboard.general.string = run.wrong.why.text } } }
            .safeAreaInset(edge: .bottom) {
                Button(T("转到节点")) {
                    let to = Core.shared.act("show", ["tab": run.tab.u64, "id": run.wrong.node.u64])
                    Desk.shared.panel = .node
                    CanvasView.shared.go(to)
                }
                .buttonStyle(.solidWide).padding(12)
            }
    }
}
