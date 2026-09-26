//
//  AppDelegate.swift
//  EngiAI
//
//  Menu bar application for managing the EngiAI Docker services
//

import Cocoa
import UserNotifications

class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, UNUserNotificationCenterDelegate {

    private static let dashboardURL = URL(string: "http://localhost:8501")!

    private var statusItem: NSStatusItem?
    private let dockerManager = DockerManager()
    private var statusMenu: NSMenu!

    // Menu items we update as state changes
    private var statusMenuItem: NSMenuItem!
    private var servicesMenuItem: NSMenuItem!
    private var projectMenuItem: NSMenuItem!
    private var hpcMenuItem: NSMenuItem!

    private var hpcManager: HPCManager {
        HPCManager(projectDirectory: dockerManager.projectDirectory)
    }

    /// Result of the last cluster probe. On-demand only — polling a login node every
    /// 30 seconds alongside the Docker check would be both slow and impolite.
    private enum ClusterCheckState {
        case notChecked
        case checking
        case result(ClusterReachability)
    }

    private var clusterCheckState: ClusterCheckState = .notChecked
    private var startMenuItem: NSMenuItem!
    private var stopMenuItem: NSMenuItem!
    private var restartMenuItem: NSMenuItem!
    private var installDockerMenuItem: NSMenuItem!

    /// Non-nil while a Compose command is in flight, which blocks overlapping actions.
    private var runningOperation: String?

    /// The in-flight operation, retained so quitting can cancel it instead of being blocked.
    private var operationTask: Task<Void, Never>?

    /// Whether banners can actually be delivered. Notification registration fails outright
    /// for an unsigned app running outside /Applications, so this stays false there and the
    /// menu's status line becomes the only feedback channel.
    private var notificationsAuthorized = false

    /// Background poll so a container that dies while the menu is closed is still noticed.
    private var monitorTask: Task<Void, Never>?

    /// Previous snapshot, used to spot services that dropped without us asking.
    private var lastStatus: ServicesStatus?

    private static let pollInterval = Duration.seconds(30)

    func applicationDidFinishLaunching(_ notification: Notification) {
        print("🚀 EngiAI starting...")

        configureNotifications()

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)

        guard let button = statusItem?.button else {
            print("❌ Failed to create status bar button")
            showAlert(title: "Failed to create menu bar icon",
                      message: "The app is running but cannot create its menu bar icon.")
            return
        }

        // Paint an icon synchronously. refreshStatus() only updates it once Docker answers,
        // which can take seconds or never, and an unpainted status item is an invisible
        // gap in the menu bar rather than a missing picture.
        updateIcon(for: .unknown)
        if button.image == nil {
            // Fall back to text if SF Symbols are unavailable.
            button.title = "EA"
        }

        setupMenu()
        refreshStatus()
        startMonitoring()
        print("✅ App fully initialized - look for the CPU icon in the menu bar!")
    }

    /// Polls in the background so the icon and menu stay truthful even when the menu is
    /// never opened, and so an unexpected container death actually surfaces.
    private func startMonitoring() {
        monitorTask = Task {
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: Self.pollInterval)
                } catch {
                    return
                }
                // Skip while we are mid-operation; that path reports its own progress.
                guard !Task.isCancelled, runningOperation == nil else { continue }

                let status = await dockerManager.currentStatus()
                guard runningOperation == nil else { continue }
                handle(status, reportUnexpectedChanges: true)
            }
        }
    }

    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool {
        true
    }

    // MARK: - Menu

    private func setupMenu() {
        statusMenu = NSMenu()
        statusMenu.delegate = self

        // AppKit auto-enabling would override every isEnabled we set, leaving Start and
        // Stop clickable while an operation is already in flight.
        statusMenu.autoenablesItems = false

        let titleItem = NSMenuItem(title: "EngiAI", action: nil, keyEquivalent: "")
        titleItem.isEnabled = false
        statusMenu.addItem(titleItem)

        statusMenu.addItem(NSMenuItem.separator())

        statusMenuItem = NSMenuItem(title: "Status: Checking…", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        statusMenu.addItem(statusMenuItem)

        servicesMenuItem = NSMenuItem(title: "Services", action: nil, keyEquivalent: "")
        servicesMenuItem.submenu = NSMenu()
        statusMenu.addItem(servicesMenuItem)

        projectMenuItem = NSMenuItem(title: "Project: —", action: nil, keyEquivalent: "")
        projectMenuItem.isEnabled = false
        statusMenu.addItem(projectMenuItem)

        statusMenu.addItem(NSMenuItem.separator())

        startMenuItem = NSMenuItem(title: "Start Services", action: #selector(startServices), keyEquivalent: "s")
        startMenuItem.target = self
        statusMenu.addItem(startMenuItem)

        stopMenuItem = NSMenuItem(title: "Stop Services", action: #selector(stopServices), keyEquivalent: "t")
        stopMenuItem.target = self
        statusMenu.addItem(stopMenuItem)

        restartMenuItem = NSMenuItem(title: "Restart Services", action: #selector(restartServices), keyEquivalent: "r")
        restartMenuItem.target = self
        statusMenu.addItem(restartMenuItem)

        // Only shown when no docker executable can be found.
        installDockerMenuItem = NSMenuItem(title: "Install Docker Desktop…",
                                           action: #selector(openDockerDownload),
                                           keyEquivalent: "")
        installDockerMenuItem.target = self
        installDockerMenuItem.isHidden = true
        statusMenu.addItem(installDockerMenuItem)

        statusMenu.addItem(NSMenuItem.separator())

        let openItem = NSMenuItem(title: "Open Dashboard", action: #selector(openDashboard), keyEquivalent: "o")
        openItem.target = self
        statusMenu.addItem(openItem)

        let logsItem = NSMenuItem(title: "View Logs", action: #selector(viewLogs), keyEquivalent: "l")
        logsItem.target = self
        statusMenu.addItem(logsItem)

        let chooseFolderItem = NSMenuItem(title: "Choose Project Folder…",
                                          action: #selector(chooseProjectFolder),
                                          keyEquivalent: "")
        chooseFolderItem.target = self
        statusMenu.addItem(chooseFolderItem)

        statusMenu.addItem(NSMenuItem.separator())

        hpcMenuItem = NSMenuItem(title: "HPC", action: nil, keyEquivalent: "")
        hpcMenuItem.submenu = NSMenu()
        statusMenu.addItem(hpcMenuItem)

        statusMenu.addItem(NSMenuItem.separator())

        let aboutItem = NSMenuItem(title: "About", action: #selector(showAbout), keyEquivalent: "")
        aboutItem.target = self
        statusMenu.addItem(aboutItem)

        let quitItem = NSMenuItem(title: "Quit", action: #selector(quit), keyEquivalent: "q")
        quitItem.target = self
        statusMenu.addItem(quitItem)

        statusItem?.menu = statusMenu
    }

    /// Re-check the stack every time the menu is opened so the status is never stale.
    func menuWillOpen(_ menu: NSMenu) {
        refreshStatus()
    }

    // MARK: - Actions

    @objc private func startServices() {
        performOperation("Starting") { [self] in
            try await dockerManager.startServices()
            showNotification(title: "Services Started", message: "EngiAI is running")

            // Compose returns as soon as the containers are up; Streamlit needs a
            // moment longer before the browser has anything to show.
            if await dockerManager.waitForDashboard(Self.dashboardURL) {
                NSWorkspace.shared.open(Self.dashboardURL)
            }
        }
    }

    @objc private func stopServices() {
        performOperation("Stopping") { [self] in
            try await dockerManager.stopServices()
            showNotification(title: "Services Stopped", message: "EngiAI has been stopped")
        }
    }

    @objc private func restartServices() {
        performOperation("Restarting") { [self] in
            try await dockerManager.stopServices()
            try await dockerManager.startServices()
            showNotification(title: "Services Restarted", message: "EngiAI is running")
        }
    }

    @objc private func openDockerDownload() {
        let alert = NSAlert()
        alert.messageText = "Docker Desktop Is Not Installed"
        alert.informativeText = """
        EngiAI runs the stack with Docker Compose, so Docker Desktop has to be installed \
        first. Looked in /usr/local/bin, /opt/homebrew/bin, and inside Docker.app.

        Install it, then reopen this menu — the status updates on its own.
        """
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Open Download Page")
        alert.addButton(withTitle: "Cancel")

        if runModalInFront(alert) == .alertFirstButtonReturn {
            NSWorkspace.shared.open(DockerManager.dockerDownloadURL)
        }
    }

    @objc private func openDashboard() {
        NSWorkspace.shared.open(Self.dashboardURL)
    }

    @objc private func viewLogs() {
        Task {
            do {
                try dockerManager.validateConfiguration()
                try await dockerManager.viewLogs()
            } catch {
                presentConfigurationError(error)
            }
        }
    }

    @objc private func chooseProjectFolder() {
        let panel = NSOpenPanel()
        panel.title = "Choose Project Folder"
        panel.message = "Select your engineer-assistant checkout (the folder containing \(DockerManager.composeFileName))."
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = dockerManager.projectDirectory

        // NSOpenPanel is itself an NSWindow, so it needs the same treatment.
        let response = runModalInFront(panel) { panel.runModal() }
        guard response == .OK, let url = panel.url else { return }

        dockerManager.setProjectDirectory(url)
        // A different checkout is a different stack, so diffing against the old folder's
        // services would announce drops that never happened.
        refreshStatus(reportUnexpectedChanges: false)

        do {
            try dockerManager.validateConfiguration()
        } catch {
            presentConfigurationError(error)
        }
    }

    /// Read from the bundle rather than written here, so it cannot drift from
    /// MARKETING_VERSION in the project.
    private var appVersion: String {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "unknown"
    }

    @objc private func showAbout() {
        showAlert(
            title: "EngiAI",
            message: """
            Version \(appVersion)

            A macOS menu bar launcher for the EngiAI
            Docker Compose stack.

            Project folder:
            \(dockerManager.projectDirectory.path)
            """,
            style: .informational
        )
    }

    @objc private func quit() {
        let alert = NSAlert()
        alert.messageText = "Quit EngiAI?"
        alert.informativeText = "Do you want to stop the Docker services before quitting?"
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Stop & Quit")
        alert.addButton(withTitle: "Just Quit")
        alert.addButton(withTitle: "Cancel")

        switch runModalInFront(alert) {
        case .alertFirstButtonReturn:
            // Quitting must never be refused. Cancel whatever is in flight rather than
            // routing through performOperation, whose guard would reject this outright.
            cancelRunningOperation()
            statusMenuItem.title = "Status: Stopping…"

            Task {
                do {
                    try await dockerManager.stopServices()
                } catch {
                    print("⚠️ Could not stop services before quitting: \(error.localizedDescription)")
                }
                // Terminate whether or not the stop succeeded.
                NSApplication.shared.terminate(nil)
            }
        case .alertSecondButtonReturn:
            cancelRunningOperation()
            NSApplication.shared.terminate(nil)
        default:
            break
        }
    }

    private func cancelRunningOperation() {
        operationTask?.cancel()
        operationTask = nil
        runningOperation = nil
        monitorTask?.cancel()
        monitorTask = nil
    }

    // MARK: - Status

    /// Re-reads the stack and updates the menu.
    ///
    /// Reporting is on by default, including when the menu is opened: a container that
    /// died since the last poll is news, and whoever opens the menu first should not
    /// silently absorb it into the baseline. Already-reported drops cannot repeat, since
    /// the poll that announced one also moved `lastStatus` past it. Callers that caused
    /// the change themselves pass false.
    private func refreshStatus(reportUnexpectedChanges: Bool = true) {
        projectMenuItem.title = "Project: \(dockerManager.projectDirectory.lastPathComponent)"
        projectMenuItem.toolTip = dockerManager.projectDirectory.path

        // Leave the status text alone while an operation is narrating its own progress.
        guard runningOperation == nil else { return }

        Task {
            let status = await dockerManager.currentStatus()
            guard runningOperation == nil else { return }
            handle(status, reportUnexpectedChanges: reportUnexpectedChanges)
        }
    }

    private func handle(_ status: ServicesStatus, reportUnexpectedChanges: Bool) {
        if reportUnexpectedChanges { announceChanges(from: lastStatus, to: status) }
        lastStatus = status
        apply(status)
    }

    private func apply(_ status: ServicesStatus) {
        statusMenuItem.title = "Status: \(status.displayText)"

        // With Docker absent or the project unusable, none of the actions can succeed.
        let ready = status.availability.isReady
        startMenuItem.isEnabled = ready && !status.isFullyRunning
        stopMenuItem.isEnabled = ready && status.isRunning
        restartMenuItem.isEnabled = ready

        installDockerMenuItem.isHidden = status.availability != .dockerMissing

        updateIcon(for: status)
        updateServicesSubmenu(for: status)
        updateHPCSubmenu()
    }

    /// Notifies about services that went down or turned unhealthy on their own.
    private func announceChanges(from previous: ServicesStatus?, to current: ServicesStatus) {
        guard let previous else { return }

        let dropped = Set(previous.running).subtracting(current.running).sorted()
        if !dropped.isEmpty {
            showNotification(title: "Service Stopped Unexpectedly",
                             message: dropped.joined(separator: ", "))
        }

        let newlyUnhealthy = Set(current.unhealthy).subtracting(previous.unhealthy).sorted()
        if !newlyUnhealthy.isEmpty {
            showNotification(title: "Service Unhealthy",
                             message: newlyUnhealthy.joined(separator: ", "))
        }
    }

    /// Shows the EngiAI mark in the menu bar, falling back to a warning symbol when the
    /// stack needs attention. Three distinguishable states: normal mark (all healthy),
    /// dimmed mark (nothing running), warning triangle (partial or unhealthy).
    private func updateIcon(for status: ServicesStatus) {
        guard let button = statusItem?.button else { return }

        let needsAttention = !status.availability.isReady
            || (status.isRunning && (!status.isFullyRunning || !status.unhealthy.isEmpty))
        let description = "EngiAI — \(status.displayText)"

        let image: NSImage?
        if needsAttention {
            image = NSImage(systemSymbolName: "exclamationmark.triangle.fill",
                            accessibilityDescription: description)
        } else {
            // The logo is a flat single-colour silhouette, so it works as a template and
            // picks up the menu bar's own tint in both light and dark appearances.
            image = NSImage(named: "MenuBarIcon") ?? NSImage(systemSymbolName: "cpu", accessibilityDescription: description)
        }

        if let image {
            image.isTemplate = true
            image.accessibilityDescription = description
            button.image = image
            button.title = ""
        }

        // Dim the mark when nothing is up, so "stopped" reads at a glance. An unavailable
        // stack stays undimmed — it is showing the warning triangle and wants attention.
        button.appearsDisabled = status.availability.isReady && !status.isRunning
        button.toolTip = description
    }

    private func updateServicesSubmenu(for status: ServicesStatus) {
        let submenu = NSMenu()
        submenu.autoenablesItems = false

        let services = status.allServices
        if services.isEmpty {
            let empty = NSMenuItem(title: "No services found", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            submenu.addItem(empty)
        } else {
            for service in services {
                let detail = service.status.isEmpty ? service.state : service.status
                let item = NSMenuItem(title: "\(service.name) — \(detail)", action: nil, keyEquivalent: "")
                // Stays enabled: a disabled row is drawn dimmed, which mutes the dot.
                item.isEnabled = true
                item.attributedTitle = Self.serviceRowTitle(name: service.name,
                                                            detail: detail,
                                                            condition: service.condition)
                submenu.addItem(item)
            }
        }

        servicesMenuItem.submenu = submenu
        servicesMenuItem.isEnabled = true
    }

    // MARK: - HPC

    private func updateHPCSubmenu() {
        let installed = hpcManager.isBrokerInstalled
        let submenu = NSMenu()
        submenu.autoenablesItems = false

        let statusRow = NSMenuItem(title: "", action: nil, keyEquivalent: "")
        statusRow.isEnabled = true
        statusRow.attributedTitle = Self.serviceRowTitle(
            name: "Euler broker",
            detail: installed ? "installed" : "not installed",
            condition: installed ? .healthy : .stopped
        )
        submenu.addItem(statusRow)

        let clusterRow = NSMenuItem(title: "", action: nil, keyEquivalent: "")
        clusterRow.isEnabled = true
        switch clusterCheckState {
        case .notChecked:
            clusterRow.attributedTitle = Self.serviceRowTitle(
                name: "Cluster SSH", detail: "not checked", condition: .stopped)
        case .checking:
            clusterRow.attributedTitle = Self.serviceRowTitle(
                name: "Cluster SSH", detail: "checking…", condition: .starting)
        case .result(let reachability):
            clusterRow.attributedTitle = Self.serviceRowTitle(
                name: "Cluster SSH", detail: reachability.summary, condition: reachability.condition)
            clusterRow.toolTip = reachability.advice
        }
        submenu.addItem(clusterRow)

        submenu.addItem(NSMenuItem.separator())

        let checkItem = NSMenuItem(title: "Check Cluster Connection",
                                   action: #selector(checkClusterConnection),
                                   keyEquivalent: "")
        checkItem.target = self
        checkItem.isEnabled = { if case .checking = clusterCheckState { return false } else { return true } }()
        submenu.addItem(checkItem)

        let installItem = NSMenuItem(title: installed ? "Reinstall HPC Access…" : "Set Up HPC Access…",
                                     action: #selector(setUpHPCAccess),
                                     keyEquivalent: "")
        installItem.target = self
        submenu.addItem(installItem)

        let clusterItem = NSMenuItem(title: "Set Up Cluster Environment…",
                                     action: #selector(setUpClusterEnvironment),
                                     keyEquivalent: "")
        clusterItem.target = self
        submenu.addItem(clusterItem)

        hpcMenuItem.submenu = submenu
        hpcMenuItem.isEnabled = true
    }

    @objc private func setUpHPCAccess() {
        let manager = hpcManager
        let saved = UserDefaults.standard.string(forKey: HPCManager.eulerUserDefaultsKey) ?? ""

        guard let user = promptForText(
            title: "Set Up HPC Access",
            message: "Enter your Euler username. The installer creates a dedicated service account, generates an SSH key for it, and loads a system LaunchDaemon.",
            placeholder: "euler username",
            defaultValue: saved
        ) else { return }

        guard validatedEulerUser(user) != nil else { return }

        // Show the exact privileged command before anything is authorized, so running as
        // root is never a black box.
        let confirm = NSAlert()
        confirm.messageText = "Run this command as administrator?"
        confirm.informativeText = """
        \(manager.installCommand(eulerUser: user))

        You will be asked for your administrator password. This creates the _engiai_hpc \
        service account, writes to /Library, and loads a system LaunchDaemon.
        """
        confirm.alertStyle = .warning
        confirm.addButton(withTitle: "Run as Administrator")
        confirm.addButton(withTitle: "Cancel")
        guard runModalInFront(confirm) == .alertFirstButtonReturn else { return }

        UserDefaults.standard.set(user, forKey: HPCManager.eulerUserDefaultsKey)

        performOperation("Installing HPC broker") { [self] in
            let output = try await manager.installBroker(eulerUser: user)
            updateHPCSubmenu()
            showAlert(title: "HPC Broker Installed",
                      message: output.isEmpty ? "The installer finished successfully." : output,
                      style: .informational)
        }
    }

    @objc private func checkClusterConnection() {
        if case .checking = clusterCheckState { return }

        let defaults = UserDefaults.standard
        var user = defaults.string(forKey: HPCManager.eulerUserDefaultsKey) ?? ""
        var host = defaults.string(forKey: HPCManager.eulerHostDefaultsKey) ?? HPCManager.defaultEulerHost

        // Only ask when we do not already know where to look.
        if user.isEmpty {
            guard let entered = promptForText(title: "Check Cluster Connection",
                                              message: "Enter your Euler username.",
                                              placeholder: "euler username",
                                              defaultValue: "") else { return }
            guard let valid = validatedEulerUser(entered) else { return }
            user = valid
            defaults.set(user, forKey: HPCManager.eulerUserDefaultsKey)
        }
        if host.isEmpty {
            host = HPCManager.defaultEulerHost
            defaults.set(host, forKey: HPCManager.eulerHostDefaultsKey)
        }

        clusterCheckState = .checking
        updateHPCSubmenu()

        Task {
            let reachability = await hpcManager.checkConnection(user: user, host: host)
            clusterCheckState = .result(reachability)
            updateHPCSubmenu()

            showAlert(
                title: reachability.isConnected ? "Cluster Reachable" : "Cluster Not Reachable",
                message: "\(user)@\(host) — \(reachability.summary)\n\n\(reachability.advice)",
                style: reachability.isConnected ? .informational : .warning
            )
        }
    }

    @objc private func setUpClusterEnvironment() {
        let defaults = UserDefaults.standard
        let savedUser = defaults.string(forKey: HPCManager.eulerUserDefaultsKey) ?? ""
        let savedHost = defaults.string(forKey: HPCManager.eulerHostDefaultsKey) ?? HPCManager.defaultEulerHost

        guard let user = promptForText(title: "Set Up Cluster Environment",
                                       message: "Enter your Euler username.",
                                       placeholder: "euler username",
                                       defaultValue: savedUser),
              let host = promptForText(title: "Set Up Cluster Environment",
                                       message: "Enter the cluster login host.",
                                       placeholder: HPCManager.defaultEulerHost,
                                       defaultValue: savedHost),
              validatedEulerUser(user) != nil else {
            return
        }

        defaults.set(user, forKey: HPCManager.eulerUserDefaultsKey)
        defaults.set(host, forKey: HPCManager.eulerHostDefaultsKey)

        Task {
            do {
                try await hpcManager.openClusterSetup(user: user, host: host)
            } catch {
                presentConfigurationError(error)
            }
        }
    }

    /// Applies the installer's own username rule to anything the user types.
    ///
    /// Shared by all three HPC entry points so the rule is uniform: every one of them
    /// writes to the same defaults key, and that value both goes to `ssh` as a
    /// destination — where a leading "-" would be read as an option — and pre-fills the
    /// command that later runs as root.
    private func validatedEulerUser(_ value: String) -> String? {
        guard HPCManager.isValidEulerUser(value) else {
            showAlert(title: "Invalid Username",
                      message: "“\(value)” is not a valid Euler username. Use only letters, numbers, hyphens and underscores.")
            return nil
        }
        return value
    }

    /// A single-field input prompt, used for the Euler username and host.
    private func promptForText(title: String, message: String, placeholder: String, defaultValue: String) -> String? {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.alertStyle = .informational
        alert.addButton(withTitle: "Continue")
        alert.addButton(withTitle: "Cancel")

        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.placeholderString = placeholder
        field.stringValue = defaultValue
        alert.accessoryView = field

        if let logo = NSImage(named: "AppLogo") { alert.icon = logo }
        let response = runModalInFront(alert.window) {
            alert.window.makeFirstResponder(field)
            return alert.runModal()
        }
        guard response == .alertFirstButtonReturn else { return nil }

        let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    static func statusColor(for condition: ServiceState.Condition) -> NSColor {
        switch condition {
        case .healthy:   return .systemGreen
        case .starting:  return .systemOrange
        case .unhealthy: return .systemRed
        case .stopped:   return .systemGray
        }
    }

    /// A row title carrying a coloured status dot.
    ///
    /// The dot lives in the title rather than in `NSMenuItem.image`. Menu item images are
    /// subject to template flattening and disabled-state dimming, both of which silently
    /// discard colour; an attributed string's foreground colour is drawn as written.
    static func serviceRowTitle(name: String, detail: String, condition: ServiceState.Condition) -> NSAttributedString {
        let font = NSFont.menuFont(ofSize: NSFont.systemFontSize)
        let title = NSMutableAttributedString(
            string: "● ",
            attributes: [.foregroundColor: statusColor(for: condition), .font: font]
        )
        title.append(NSAttributedString(
            string: "\(name) — \(detail)",
            attributes: [.foregroundColor: NSColor.labelColor, .font: font]
        ))
        return title
    }

    /// Runs a Compose operation, keeping the menu in a consistent state throughout.
    private func performOperation(_ label: String, _ work: @escaping () async throws -> Void) {
        guard runningOperation == nil else {
            showAlert(title: "Operation in Progress",
                      message: "\(runningOperation!) is still running. Wait for it to finish and try again.")
            return
        }

        runningOperation = label
        statusMenuItem.title = "Status: \(label)…"
        startMenuItem.isEnabled = false
        stopMenuItem.isEnabled = false
        restartMenuItem.isEnabled = false

        operationTask = Task {
            do {
                try await work()
            } catch is CancellationError {
                // Quitting cancelled us; there is nobody left to report to.
            } catch {
                presentConfigurationError(error)
            }
            runningOperation = nil
            operationTask = nil
            // We just changed the stack on purpose; a stop must not report itself as an
            // unexpected drop. This still refreshes the baseline for the next poll.
            refreshStatus(reportUnexpectedChanges: false)
        }
    }

    // MARK: - User Feedback

    private func presentConfigurationError(_ error: Error) {
        // A missing .env is recoverable when the repo ships an example we can copy.
        if case LauncherError.environmentFileMissing = error, dockerManager.canSeedEnvironmentFile {
            let alert = NSAlert()
            alert.messageText = "Configuration Required"
            alert.informativeText = """
            No .env file was found in the project folder.

            Create one from \(DockerManager.environmentExampleFileName)? You will still need to fill in your API keys before the stack will work.
            """
            alert.alertStyle = .warning
            alert.addButton(withTitle: "Create .env")
            alert.addButton(withTitle: "Cancel")

            guard runModalInFront(alert) == .alertFirstButtonReturn else { return }

            do {
                try dockerManager.seedEnvironmentFileFromExample()
                NSWorkspace.shared.activateFileViewerSelecting([dockerManager.environmentFileURL])
            } catch {
                showAlert(title: "Could Not Create .env", message: error.localizedDescription)
            }
            return
        }

        // Compose failures carry raw stderr, which can be hundreds of lines. An NSAlert
        // cannot scroll, so show a preview and offer the full text on the pasteboard.
        if case LauncherError.commandFailed(let output) = error {
            presentCommandFailure(output)
            return
        }

        let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        showAlert(title: "EngiAI", message: message)
    }

    private func presentCommandFailure(_ output: String) {
        let lines = output.split(whereSeparator: \.isNewline).map(String.init)
        let previewLimit = 8
        let preview = lines.prefix(previewLimit).joined(separator: "\n")
        let omitted = max(0, lines.count - previewLimit)

        let alert = NSAlert()
        alert.messageText = "Docker Compose Failed"
        alert.informativeText = lines.isEmpty
            ? "The command failed without producing any output."
            : preview + (omitted > 0 ? "\n\n(+\(omitted) more lines — use Copy Details)" : "")
        alert.alertStyle = .warning
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Copy Details")
        alert.addButton(withTitle: "View Logs")

        switch runModalInFront(alert) {
        case .alertSecondButtonReturn:
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(output, forType: .string)
        case .alertThirdButtonReturn:
            viewLogs()
        default:
            break
        }
    }

    private func showAlert(title: String, message: String, style: NSAlert.Style = .warning) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.alertStyle = style
        alert.addButton(withTitle: "OK")

        runModalInFront(alert)
    }

    /// Runs a modal window, forcing it in front of every other app first.
    ///
    /// An LSUIElement app is usually not frontmost, and macOS ignores activation requests
    /// from apps that aren't — so `NSApp.activate` alone can leave the window ordered
    /// *behind* the front app while `runModal()` blocks the main thread. The app then looks
    /// frozen: the menu bar icon stops responding and there is no visible window to dismiss.
    @discardableResult
    private func runModalInFront(_ window: NSWindow, runModal: () -> NSApplication.ModalResponse) -> NSApplication.ModalResponse {
        NSApp.activate()
        window.level = .modalPanel
        window.collectionBehavior.insert(.moveToActiveSpace)
        window.makeKeyAndOrderFront(nil)
        return runModal()
    }

    @discardableResult
    private func runModalInFront(_ alert: NSAlert) -> NSApplication.ModalResponse {
        // NSAlert resolves its default icon through Launch Services, which hands back the
        // generic application icon for an ad-hoc app outside /Applications. Set ours
        // explicitly so About and the error dialogs are branded regardless of icon caches.
        if let logo = NSImage(named: "AppLogo") ?? NSApp.applicationIconImage {
            alert.icon = logo
        }
        return runModalInFront(alert.window) { alert.runModal() }
    }

    /// Asks for notification permission only when the system has not already decided.
    ///
    /// Re-requesting after a denial throws every launch, and macOS will not re-prompt, so
    /// the old unconditional request just logged an error on each start.
    private func configureNotifications() {
        let center = UNUserNotificationCenter.current()
        center.delegate = self

        Task {
            let settings = await center.notificationSettings()

            switch settings.authorizationStatus {
            case .authorized, .provisional:
                notificationsAuthorized = true

            case .notDetermined:
                do {
                    notificationsAuthorized = try await center.requestAuthorization(options: [.alert, .sound])
                } catch {
                    notificationsAuthorized = false
                    print("ℹ️ Notifications unavailable: \(error.localizedDescription)")
                }

            case .denied:
                notificationsAuthorized = false
                print("ℹ️ Notifications are turned off for EngiAI — the menu status line is the feedback channel.")

            @unknown default:
                notificationsAuthorized = false
            }
        }
    }

    /// The EngiAI mark, as a file the notification can display.
    ///
    /// Notification Center draws a banner's icon from whatever Launch Services reports for
    /// the bundle, and for an ad-hoc signed app running out of DerivedData that is the
    /// generic application icon — no amount of cache clearing changes it. An attachment is
    /// rendered from a file we hand over, so it is unaffected by that resolution.
    private static func logoAttachment() -> UNNotificationAttachment? {
        guard let logo = NSImage(named: "AppLogo") else { return nil }

        let side: CGFloat = 256
        let canvas = NSImage(size: NSSize(width: side, height: side))
        canvas.lockFocus()
        logo.draw(in: NSRect(x: 0, y: 0, width: side, height: side))
        canvas.unlockFocus()

        guard let tiff = canvas.tiffRepresentation,
              let bitmap = NSBitmapImageRep(data: tiff),
              let png = bitmap.representation(using: .png, properties: [:]) else {
            return nil
        }

        // The system takes ownership of the file it is given, so supply a fresh one.
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("EngiAI-banner-\(UUID().uuidString.prefix(8)).png")
        do {
            try png.write(to: url)
            return try UNNotificationAttachment(identifier: "engiai-logo", url: url, options: nil)
        } catch {
            print("⚠️ Could not attach the logo to the notification: \(error.localizedDescription)")
            return nil
        }
    }

    private func showNotification(title: String, message: String) {
        // Posting while unauthorized fails silently; skip it rather than pretending.
        guard notificationsAuthorized else {
            print("🔔 (suppressed) \(title): \(message)")
            return
        }

        let content = UNMutableNotificationContent()
        content.title = title
        content.body = message
        content.sound = .default
        if let attachment = Self.logoAttachment() {
            content.attachments = [attachment]
        }

        let request = UNNotificationRequest(
            identifier: UUID().uuidString,
            content: content,
            trigger: nil
        )

        UNUserNotificationCenter.current().add(request) { error in
            if let error = error {
                print("Failed to deliver notification: \(error)")
            }
        }
    }

    // Show notifications even when the app is frontmost.
    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                willPresent notification: UNNotification,
                                withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        completionHandler([.banner, .sound])
    }
}
