//
//  DockerManager.swift
//  EngiAI
//
//  Drives the EngiAI Docker Compose stack that lives in the
//  project repository on disk.
//

import Foundation
import AppKit

/// The captured result of running an external process.
struct ProcessOutput: Sendable {
    let terminationStatus: Int32
    let standardOutput: String
    let standardError: String

    var succeeded: Bool { terminationStatus == 0 }

    /// The text worth showing the user: stderr when the command failed, stdout otherwise.
    var message: String {
        let preferred = succeeded ? standardOutput : (standardError.isEmpty ? standardOutput : standardError)
        return preferred.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// One Compose service as reported by `docker compose ps`.
struct ServiceState: Sendable {
    /// How a service reads to the user, collapsing state and healthcheck into one axis.
    enum Condition: Sendable, Equatable {
        case healthy
        case starting
        case unhealthy
        case stopped
    }

    let name: String
    /// "running", "exited", "created", or "absent" when Compose has no container for it.
    let state: String
    /// "healthy", "unhealthy", "starting", or empty when the service has no healthcheck.
    let health: String
    /// Human-readable summary, e.g. "Up 2 minutes (healthy)".
    let status: String

    var isRunning: Bool { state == "running" }

    var condition: Condition {
        guard isRunning else { return .stopped }
        switch health {
        // No healthcheck declared means "running" is as much as we can know.
        case "", "healthy": return .healthy
        case "starting":    return .starting
        default:            return .unhealthy
        }
    }
}

/// Whether the stack can be talked to at all, as distinct from whether it is running.
enum StackAvailability: Sendable, Equatable {
    /// Docker is present and the project folder is usable.
    case ready
    /// No `docker` executable was found, so nothing can be reported or started.
    case dockerMissing
    /// The project folder is not a usable checkout; carries the reason.
    case projectUnusable(String)

    var isReady: Bool { self == .ready }
}

/// A snapshot of the Compose stack.
struct ServicesStatus: Sendable {
    /// Services Compose actually knows about, from `ps`.
    let services: [ServiceState]
    /// Service names declared in the compose file, from `config --services`.
    let defined: [String]

    /// Whether we could ask at all. Without this, "Docker is not installed" and "nothing
    /// is running" both collapse to "Stopped", which is actively misleading.
    let availability: StackAvailability

    init(services: [ServiceState], defined: [String], availability: StackAvailability = .ready) {
        self.services = services
        self.defined = defined
        self.availability = availability
    }

    static let unknown = ServicesStatus(services: [], defined: [])

    static func unavailable(_ availability: StackAvailability) -> ServicesStatus {
        ServicesStatus(services: [], defined: [], availability: availability)
    }

    var running: [String] { services.filter(\.isRunning).map(\.name) }
    var isRunning: Bool { !running.isEmpty }
    var isFullyRunning: Bool { !defined.isEmpty && running.count == defined.count }

    var unhealthy: [String] { services.filter { $0.condition == .unhealthy }.map(\.name) }
    var starting: [String] { services.filter { $0.condition == .starting }.map(\.name) }

    var displayText: String {
        switch availability {
        case .dockerMissing:  return "Docker Desktop not installed"
        case .projectUnusable: return "Project folder not set up"
        case .ready:          break
        }

        guard isRunning else { return "Stopped" }
        guard !defined.isEmpty else { return "Running ✓" }

        let count = "(\(running.count)/\(defined.count))"
        if !isFullyRunning { return "Partially running \(count)" }
        if !unhealthy.isEmpty { return "Unhealthy \(count)" }
        if !starting.isEmpty { return "Starting up \(count)" }
        return "Running ✓ \(count)"
    }

    /// Every declared service in compose-file order, including any Compose has not created,
    /// so the menu lists the whole stack rather than only what happens to exist.
    var allServices: [ServiceState] {
        let observed = Dictionary(services.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        return defined.map { name in
            observed[name] ?? ServiceState(name: name, state: "absent", health: "", status: "Not created")
        }
    }
}

/// Everything that can go wrong before or while talking to Docker.
enum LauncherError: LocalizedError {
    case projectDirectoryMissing(URL)
    case composeFileMissing(URL)
    case wrapperScriptMissing(URL)
    case environmentFileMissing(URL)
    case dockerExecutableMissing
    case dockerDesktopFailedToOpen(String)
    case dockerDidNotBecomeReady(seconds: Int)
    case commandFailed(String)

    var errorDescription: String? {
        switch self {
        case .projectDirectoryMissing(let url):
            return "The project folder does not exist:\n\(url.path)\n\nUse “Choose Project Folder…” to point the launcher at your engineer-assistant checkout."
        case .composeFileMissing(let url):
            return "No \(DockerManager.composeFileName) found in the project folder:\n\(url.path)\n\nUse “Choose Project Folder…” to pick the right folder."
        case .wrapperScriptMissing(let url):
            return "No \(DockerManager.wrapperScriptName) found in the project folder:\n\(url.path)\n\nThis script prepares the MMORE bind-mount targets and is required to start the stack."
        case .environmentFileMissing(let url):
            return "No .env file found in the project folder:\n\(url.path)\n\nCompose reads environment variables from this file. Create it from .env.example and fill in your API keys."
        case .dockerExecutableMissing:
            return "Could not find the docker executable. Install Docker Desktop and try again."
        case .dockerDesktopFailedToOpen(let reason):
            return "Could not launch Docker Desktop: \(reason)"
        case .dockerDidNotBecomeReady(let seconds):
            return "Docker Desktop did not become ready within \(seconds) seconds. Start it manually and try again."
        case .commandFailed(let output):
            return output.isEmpty ? "The Docker Compose command failed." : output
        }
    }
}

final class DockerManager {

    static let composeFileName = "docker-compose.yml"
    static let wrapperScriptName = "docker-compose-wrapper.sh"
    static let environmentFileName = ".env"
    static let environmentExampleFileName = ".env.example"

    /// UserDefaults key holding the path to the engineer-assistant checkout.
    static let projectDirectoryDefaultsKey = "ProjectDirectoryPath"

    /// Where to look for the checkout when the user has not chosen a folder.
    ///
    /// The launcher's own sources live in `macos-app/` inside the checkout, so the
    /// build-time location of this file identifies the checkout the app belongs to —
    /// no path has to be hardcoded. The built bundle itself lives in DerivedData
    /// rather than in the repo, so it is only a useful signal when someone has copied
    /// the app into a checkout; that case is checked second. The home-directory guess
    /// is the last resort for a bundle installed somewhere unrelated, such as
    /// /Applications on a machine whose sources have moved.
    static var defaultProjectDirectory: URL {
        if let checkout = enclosingCheckout(of: URL(fileURLWithPath: #filePath)) { return checkout }
        if let checkout = enclosingCheckout(of: Bundle.main.bundleURL) { return checkout }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Desktop/engineer-assistant")
    }

    /// Walks up from `url` to the nearest enclosing directory that looks like a checkout.
    ///
    /// Both callers pass absolute paths, so the loop ends at "/". The empty check makes it
    /// terminate unconditionally rather than relying on that.
    private static func enclosingCheckout(of url: URL) -> URL? {
        var directory = url.standardizedFileURL.deletingLastPathComponent()
        while directory.path != "/", !directory.path.isEmpty {
            if looksLikeCheckout(directory) { return directory }
            directory = directory.deletingLastPathComponent()
        }
        return nil
    }

    /// A directory is a plausible checkout when it holds both files the launcher drives:
    /// the compose file and the wrapper script. Matching on the compose file alone would
    /// claim any unrelated Compose project the app happened to sit inside.
    private static func looksLikeCheckout(_ directory: URL) -> Bool {
        let fileManager = FileManager.default
        return fileManager.fileExists(atPath: directory.appendingPathComponent(composeFileName).path)
            && fileManager.fileExists(atPath: directory.appendingPathComponent(wrapperScriptName).path)
    }

    /// The engineer-assistant checkout the launcher operates on.
    private(set) var projectDirectory: URL

    /// Resolved path to the `docker` executable, or nil if Docker Desktop is not installed.
    private let dockerExecutable: URL?

    init() {
        if let storedPath = UserDefaults.standard.string(forKey: Self.projectDirectoryDefaultsKey),
           !storedPath.isEmpty {
            projectDirectory = URL(fileURLWithPath: storedPath, isDirectory: true)
        } else {
            projectDirectory = Self.defaultProjectDirectory
        }

        dockerExecutable = Self.locateDockerExecutable()

        print("📂 Project folder: \(projectDirectory.path)")
        print("🐳 Docker executable: \(dockerExecutable?.path ?? "not found")")
    }

    // MARK: - Project Location

    var composeFileURL: URL { projectDirectory.appendingPathComponent(Self.composeFileName) }
    var wrapperScriptURL: URL { projectDirectory.appendingPathComponent(Self.wrapperScriptName) }
    var environmentFileURL: URL { projectDirectory.appendingPathComponent(Self.environmentFileName) }
    var environmentExampleURL: URL { projectDirectory.appendingPathComponent(Self.environmentExampleFileName) }

    func setProjectDirectory(_ url: URL) {
        projectDirectory = url
        UserDefaults.standard.set(url.path, forKey: Self.projectDirectoryDefaultsKey)
        print("📂 Project folder changed to: \(url.path)")
    }

    /// Throws if the project folder is not a usable engineer-assistant checkout.
    func validateConfiguration() throws {
        let fileManager = FileManager.default
        var isDirectory: ObjCBool = false

        guard fileManager.fileExists(atPath: projectDirectory.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw LauncherError.projectDirectoryMissing(projectDirectory)
        }
        guard fileManager.fileExists(atPath: composeFileURL.path) else {
            throw LauncherError.composeFileMissing(projectDirectory)
        }
        guard fileManager.fileExists(atPath: wrapperScriptURL.path) else {
            throw LauncherError.wrapperScriptMissing(projectDirectory)
        }
        guard fileManager.fileExists(atPath: environmentFileURL.path) else {
            throw LauncherError.environmentFileMissing(projectDirectory)
        }
    }

    /// True when the project has a `.env.example` we could seed a missing `.env` from.
    var canSeedEnvironmentFile: Bool {
        FileManager.default.fileExists(atPath: environmentExampleURL.path)
            && !FileManager.default.fileExists(atPath: environmentFileURL.path)
    }

    /// Copies `.env.example` to `.env` so the user only has to fill in their API keys.
    func seedEnvironmentFileFromExample() throws {
        try FileManager.default.copyItem(at: environmentExampleURL, to: environmentFileURL)
        print("✅ Created .env from .env.example at \(environmentFileURL.path)")
    }

    // MARK: - Docker Desktop

    func isDockerRunning() async -> Bool {
        guard let dockerExecutable else { return false }
        let result = await Self.runProcess(
            executableURL: dockerExecutable,
            arguments: ["info"],
            workingDirectory: nil,
            environment: environment
        )
        return result.succeeded
    }

    /// Launches Docker Desktop and waits for its daemon to answer `docker info`.
    func startDockerDesktop(timeout: Int = 90) async throws {
        guard dockerExecutable != nil else { throw LauncherError.dockerExecutableMissing }

        let dockerAppURL = URL(fileURLWithPath: "/Applications/Docker.app")
        do {
            try await NSWorkspace.shared.openApplication(
                at: dockerAppURL,
                configuration: NSWorkspace.OpenConfiguration()
            )
        } catch {
            throw LauncherError.dockerDesktopFailedToOpen(error.localizedDescription)
        }

        let deadline = Date().addingTimeInterval(TimeInterval(timeout))
        while Date() < deadline {
            try Task.checkCancellation()
            if await isDockerRunning() { return }
            try await Task.sleep(for: .seconds(2))
        }
        throw LauncherError.dockerDidNotBecomeReady(seconds: timeout)
    }

    // MARK: - Compose Operations

    /// Brings the stack up. Runs through the repo's wrapper script, which creates the
    /// MMORE bind-mount directories and Milvus Lite database files that Compose expects.
    /// Whether a `docker` executable was found at all.
    var isDockerInstalled: Bool { dockerExecutable != nil }

    /// Where to send someone who does not have Docker Desktop.
    static let dockerDownloadURL = URL(string: "https://www.docker.com/products/docker-desktop/")!

    func startServices() async throws {
        // Fail immediately rather than trying to launch a Docker Desktop that is not there
        // and then timing out ninety seconds later.
        guard isDockerInstalled else { throw LauncherError.dockerExecutableMissing }
        try validateConfiguration()

        if await isDockerRunning() == false {
            try await startDockerDesktop()
        }

        let result = await runWrapperScript(arguments: ["up", "-d"])
        guard result.succeeded else {
            throw LauncherError.commandFailed(result.message)
        }
    }

    func stopServices() async throws {
        try validateConfiguration()

        let result = await runWrapperScript(arguments: ["down"])
        guard result.succeeded else {
            throw LauncherError.commandFailed(result.message)
        }
    }

    func currentStatus() async -> ServicesStatus {
        guard let dockerExecutable else {
            return .unavailable(.dockerMissing)
        }
        do {
            try validateConfiguration()
        } catch {
            let reason = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return .unavailable(.projectUnusable(reason))
        }

        // No `-f`: the working directory already anchors Compose, and letting it resolve
        // its own files means a COMPOSE_FILE set in the project .env is honoured. Naming
        // the compose file here would describe a different stack than the one the wrapper
        // script starts, which does honour it — with an overlay that adds a service, this
        // menu would simply never mention it.
        async let psResult = Self.runProcess(
            executableURL: dockerExecutable,
            arguments: ["compose", "ps", "--all", "--format", "json"],
            workingDirectory: projectDirectory,
            environment: environment
        )
        async let definedResult = Self.runProcess(
            executableURL: dockerExecutable,
            arguments: ["compose", "config", "--services"],
            workingDirectory: projectDirectory,
            environment: environment
        )

        let ps = await psResult
        let defined = await definedResult

        return ServicesStatus(
            services: ps.succeeded ? Self.parseServices(from: ps.standardOutput) : [],
            defined: defined.succeeded ? Self.serviceNames(from: defined.standardOutput) : []
        )
    }

    /// Parses `docker compose ps --format json`, which emits one JSON object per line
    /// rather than a single JSON array — decoding the whole output as an array fails.
    static func parseServices(from output: String) -> [ServiceState] {
        output.split(whereSeparator: \.isNewline).compactMap { line in
            guard let data = line.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = object["Service"] as? String,
                  !name.isEmpty else {
                return nil
            }
            return ServiceState(
                name: name,
                state: object["State"] as? String ?? "",
                health: object["Health"] as? String ?? "",
                status: object["Status"] as? String ?? ""
            )
        }
    }

    /// Polls the Streamlit dashboard so we only open the browser once it answers.
    /// Returns false promptly if the surrounding operation is cancelled.
    func waitForDashboard(_ url: URL, timeout: Int = 60) async -> Bool {
        let deadline = Date().addingTimeInterval(TimeInterval(timeout))
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        request.timeoutInterval = 5
        request.cachePolicy = .reloadIgnoringLocalCacheData

        while Date() < deadline {
            if Task.isCancelled { return false }
            if let (_, response) = try? await URLSession.shared.data(for: request),
               let http = response as? HTTPURLResponse,
               http.statusCode < 500 {
                return true
            }
            do {
                try await Task.sleep(for: .seconds(2))
            } catch {
                return false
            }
        }
        return false
    }

    /// Opens Terminal tailing the Compose logs for this project.
    ///
    /// This writes an executable `.command` file and hands it to Terminal rather than
    /// driving Terminal with AppleScript. Apple Events would require the
    /// `com.apple.security.automation.apple-events` entitlement under Hardened Runtime
    /// plus a TCC approval that resets whenever the app is re-signed; opening a
    /// document needs neither.
    func viewLogs() async throws {
        let dockerCommand = dockerExecutable?.path ?? "docker"
        let script = """
        #!/bin/bash
        cd \(Self.shellQuoted(projectDirectory.path)) || exit 1
        echo "Tailing EngiAI logs — press Control-C to stop."
        exec \(Self.shellQuoted(dockerCommand)) compose logs -f

        """

        try await TerminalLauncher.run(script: script, filePrefix: Self.logScriptPrefix)
    }

    private static let logScriptPrefix = "EngiAI-logs-"

    // MARK: - Private Helpers

    private func runWrapperScript(arguments: [String]) async -> ProcessOutput {
        // Invoke through bash rather than relying on the script's execute bit, which
        // does not survive every way a repository can be copied around.
        await Self.runProcess(
            executableURL: URL(fileURLWithPath: "/bin/bash"),
            arguments: [wrapperScriptURL.path] + arguments,
            workingDirectory: projectDirectory,
            environment: environment
        )
    }

    /// The wrapper script calls `docker` by name, but a GUI app inherits launchd's
    /// minimal PATH, so Docker's own bin directory has to be spliced in.
    private var environment: [String: String] {
        var environment = ProcessInfo.processInfo.environment
        var searchPaths: [String] = []
        if let dockerDirectory = dockerExecutable?.deletingLastPathComponent().path {
            searchPaths.append(dockerDirectory)
        }
        searchPaths.append(contentsOf: [
            "/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"
        ])
        if let inherited = environment["PATH"] {
            searchPaths.append(contentsOf: inherited.split(separator: ":").map(String.init))
        }

        var seen = Set<String>()
        environment["PATH"] = searchPaths.filter { seen.insert($0).inserted }.joined(separator: ":")
        return environment
    }

    private static func locateDockerExecutable() -> URL? {
        let candidates = [
            "/usr/local/bin/docker",
            "/opt/homebrew/bin/docker",
            "/Applications/Docker.app/Contents/Resources/bin/docker"
        ]
        return candidates
            .first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }

    private static func serviceNames(from output: String) -> [String] {
        output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// Wraps a path in single quotes so the shell treats it as one literal argument.
    private static func shellQuoted(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Runs a process off the main thread and returns its exit status and output.
    /// Shared with HPCManager, which needs the same off-main execution.
    nonisolated static func runProcess(
        executableURL: URL,
        arguments: [String],
        workingDirectory: URL?,
        environment: [String: String]
    ) async -> ProcessOutput {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: runProcessSynchronously(
                    executableURL: executableURL,
                    arguments: arguments,
                    workingDirectory: workingDirectory,
                    environment: environment
                ))
            }
        }
    }

    /// Reference box so a pipe reader on another queue can hand its data back.
    /// Explicitly nonisolated: the target defaults to main-actor isolation, but this
    /// is only ever touched from the process-running background queues.
    private nonisolated final class DataBox: @unchecked Sendable {
        var data = Data()
    }

    private nonisolated static func runProcessSynchronously(
        executableURL: URL,
        arguments: [String],
        workingDirectory: URL?,
        environment: [String: String]
    ) -> ProcessOutput {
        let process = Process()
        process.executableURL = executableURL
        process.arguments = arguments
        process.environment = environment
        if let workingDirectory {
            process.currentDirectoryURL = workingDirectory
        }

        let outputPipe = Pipe()
        let errorPipe = Pipe()
        process.standardOutput = outputPipe
        process.standardError = errorPipe

        do {
            try process.run()
        } catch {
            return ProcessOutput(
                terminationStatus: -1,
                standardOutput: "",
                standardError: "Failed to run \(executableURL.lastPathComponent): \(error.localizedDescription)"
            )
        }

        // Drain both pipes before waiting. `docker compose up` can emit far more than
        // the 64 KB pipe buffer while building, and the process would block forever
        // writing into a pipe nobody is reading.
        let errorBox = DataBox()
        let errorReader = DispatchQueue(label: "DockerManager.stderr")
        let finishedReadingError = DispatchSemaphore(value: 0)
        errorReader.async {
            errorBox.data = errorPipe.fileHandleForReading.readDataToEndOfFile()
            finishedReadingError.signal()
        }

        let outputData = outputPipe.fileHandleForReading.readDataToEndOfFile()
        finishedReadingError.wait()
        process.waitUntilExit()

        return ProcessOutput(
            terminationStatus: process.terminationStatus,
            standardOutput: String(data: outputData, encoding: .utf8) ?? "",
            standardError: String(data: errorBox.data, encoding: .utf8) ?? ""
        )
    }
}
