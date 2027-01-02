import BackgroundTasks
import UIKit

/// What happens to a run when the app goes behind others. The backend goes on with it whatever happens here; to hear of it, and to fetch what it makes, the
/// app stays awake: as a task of the user's own that the system shows with its progress (iOS 26). When the system ends that, the app sleeps, and takes the
/// run up again where it is once it is back in front.
final class Work {
    static let shared = Work()

    private var task: BGContinuedProcessingTask?
    private var asked: String?
    private var told = (title: "", under: "")
    private var grace = UIBackgroundTaskIdentifier.invalid

    private let prefix = (Bundle.main.bundleIdentifier ?? "") + ".run."

    /// The state of the queue changed.
    func follow(_ q: J) {
        let run = q.runs[0]
        let left = q.runs.list.count + q.waits.list.count
        guard left > 0 else { return over(q) }
        let title = run.title.string ?? "Korat"
        var under = run.node.text
        if run.step.exists { under += " \(run.step[0].int)/\(run.step[1].int)" }
        if asked == nil, UIApplication.shared.applicationState == .active { ask(title, under) }
        guard let task else { return }
        // (a run is a thousand parts: the system wants to see it move)
        task.progress.totalUnitCount = 1000
        task.progress.completedUnitCount = Int64((run.part.number ?? 0) * 1000)
        if told != (title, under) {
            told = (title, under)
            task.updateTitle(title, subtitle: under)
        }
    }

    private func ask(_ title: String, _ under: String) {
        let id = prefix + UUID().uuidString.prefix(8)
        asked = id
        // (called on the main queue, which is asked for here; the system ends it on any)
        BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: .main) { @Sendable task in
            nonisolated(unsafe) let task = task
            MainActor.assumeIsolated { Work.shared.began(task, id) }
        }
        let r = BGContinuedProcessingTaskRequest(identifier: id, title: title, subtitle: under)
        r.strategy = .queue
        // (refused where the system has no room for it: the run is taken up again when the app is back)
        try? BGTaskScheduler.shared.submit(r)
    }

    private func began(_ task: BGTask, _ id: String) {
        guard let task = task as? BGContinuedProcessingTask, asked == id else { return task.setTaskCompleted(success: true) }
        self.task = task
        task.expirationHandler = { @Sendable in DispatchQueue.main.async { MainActor.assumeIsolated { Work.shared.ended() } } }
        follow(Core.shared.queue)
    }

    private func ended() {
        task?.setTaskCompleted(success: false)
        task = nil
    }

    private func over(_ q: J) {
        guard asked != nil else { return }
        if task == nil, let id = asked { BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: id) }
        task?.progress.completedUnitCount = task?.progress.totalUnitCount ?? 0
        task?.setTaskCompleted(success: q.over[0].ok.yes)
        (task, asked, told) = (nil, nil, ("", ""))
        rest()
    }

    /// The app goes behind others.
    func away() {
        korat_front(false)
        Core.shared.ask("away")
        // (half a minute is the system's to give: enough for a short run to end)
        if korat_at_work(), task == nil {
            grace = UIApplication.shared.beginBackgroundTask { @Sendable in DispatchQueue.main.async { MainActor.assumeIsolated { Work.shared.rest() } } }
        }
    }

    func back() {
        rest()
        korat_front(true)
        Core.shared.act("back")
    }

    private func rest() {
        guard grace != .invalid else { return }
        UIApplication.shared.endBackgroundTask(grace)
        grace = .invalid
    }
}
