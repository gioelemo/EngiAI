//
//  EngiAITests.swift
//  EngiAITests
//
//  Covers the parts of EngiAI that interpret the output of external tools — the places
//  most likely to break quietly when Docker or OpenSSH change their wording.
//

import Testing
import Foundation
@testable import EngiAI

// MARK: - Docker `compose ps` parsing

@MainActor
@Suite("Compose ps parsing")
struct ComposePSParsingTests {

    /// Captured verbatim from `docker compose ps --all --format json`, trimmed to the keys
    /// the app reads. Note it is newline-delimited objects, NOT a JSON array.
    static let twoServices = """
    {"Service":"postgres","State":"running","Health":"healthy","Status":"Up 2 hours (healthy)"}
    {"Service":"chatbot","State":"exited","Health":"","Status":"Exited (0) 5 minutes ago"}
    """

    @Test("Parses newline-delimited objects")
    func parsesNDJSON() {
        let services = DockerManager.parseServices(from: Self.twoServices)

        #expect(services.count == 2)
        #expect(services[0].name == "postgres")
        #expect(services[0].state == "running")
        #expect(services[0].health == "healthy")
        #expect(services[0].status == "Up 2 hours (healthy)")
        #expect(services[1].name == "chatbot")
        #expect(services[1].state == "exited")
    }

    /// Guards the mistake this parser was originally written with: assuming `--format json`
    /// emits a single array. If Docker ever switches, this test starts failing loudly
    /// instead of every service silently appearing absent.
    @Test("A JSON array yields nothing, rather than being silently misread")
    func jsonArrayIsNotSupported() {
        let asArray = """
        [{"Service":"postgres","State":"running","Health":"healthy","Status":"Up"}]
        """
        #expect(DockerManager.parseServices(from: asArray).isEmpty)
    }

    @Test("Skips blank and malformed lines without losing the good ones")
    func skipsUnparseableLines() {
        let mixed = """
        {"Service":"postgres","State":"running","Health":"healthy","Status":"Up"}

        not json at all
        {"State":"running","Status":"Up"}
        {"Service":"","State":"running","Status":"Up"}
        {"Service":"chatbot","State":"running","Health":"","Status":"Up"}
        """
        let services = DockerManager.parseServices(from: mixed)
        #expect(services.map(\.name) == ["postgres", "chatbot"])
    }

    @Test("Empty output yields no services")
    func emptyOutput() {
        #expect(DockerManager.parseServices(from: "").isEmpty)
        #expect(DockerManager.parseServices(from: "\n\n").isEmpty)
    }

    @Test("Missing optional keys default to empty rather than failing the line")
    func toleratesMissingKeys() {
        let sparse = #"{"Service":"postgres"}"#
        let services = DockerManager.parseServices(from: sparse)
        #expect(services.count == 1)
        #expect(services[0].state.isEmpty)
        #expect(services[0].health.isEmpty)
    }
}

// MARK: - Service condition

@MainActor
@Suite("Service condition")
struct ServiceConditionTests {

    private func service(state: String, health: String) -> ServiceState {
        ServiceState(name: "svc", state: state, health: health, status: "")
    }

    @Test("A running service with a passing healthcheck is healthy")
    func runningHealthy() {
        #expect(service(state: "running", health: "healthy").condition == .healthy)
    }

    /// A service with no healthcheck reports empty health. Treating that as unhealthy
    /// would paint most stacks red for no reason.
    @Test("No healthcheck counts as healthy when running")
    func runningWithoutHealthcheck() {
        #expect(service(state: "running", health: "").condition == .healthy)
    }

    @Test("Still inside start_period is starting, not broken")
    func runningStarting() {
        #expect(service(state: "running", health: "starting").condition == .starting)
    }

    @Test("Failing healthcheck is unhealthy")
    func runningUnhealthy() {
        #expect(service(state: "running", health: "unhealthy").condition == .unhealthy)
    }

    @Test("Anything not running is stopped, regardless of stale health text",
          arguments: ["exited", "created", "paused", "absent", ""])
    func notRunning(state: String) {
        #expect(service(state: state, health: "healthy").condition == .stopped)
    }
}

// MARK: - Status summary

@MainActor
@Suite("Status summary")
struct StatusSummaryTests {

    private let allNames = ["postgres", "chatbot", "mmore"]

    private func status(running: [String], unhealthy: [String] = [], starting: [String] = []) -> ServicesStatus {
        let services = allNames.map { name in
            let isRunning = running.contains(name)
            let health: String
            if unhealthy.contains(name) { health = "unhealthy" }
            else if starting.contains(name) { health = "starting" }
            else { health = isRunning ? "healthy" : "" }
            return ServiceState(name: name,
                                state: isRunning ? "running" : "exited",
                                health: health,
                                status: "")
        }
        return ServicesStatus(services: services, defined: allNames)
    }

    @Test("Everything healthy")
    func fullyRunning() {
        let s = status(running: allNames)
        #expect(s.displayText == "Running ✓ (3/3)")
        #expect(s.isFullyRunning)
    }

    @Test("Some containers down")
    func partial() {
        let s = status(running: ["postgres"])
        #expect(s.displayText == "Partially running (1/3)")
        #expect(s.isRunning)
        #expect(!s.isFullyRunning)
    }

    @Test("Nothing running")
    func stopped() {
        let s = status(running: [])
        #expect(s.displayText == "Stopped")
        #expect(!s.isRunning)
    }

    /// All up but one failing its healthcheck must not read as "Running ✓".
    @Test("Unhealthy outranks a full running count")
    func unhealthyWins() {
        let s = status(running: allNames, unhealthy: ["mmore"])
        #expect(s.displayText == "Unhealthy (3/3)")
        #expect(s.unhealthy == ["mmore"])
    }

    @Test("Starting is distinguished from healthy")
    func startingReported() {
        let s = status(running: allNames, starting: ["chatbot"])
        #expect(s.displayText == "Starting up (3/3)")
    }

    /// The bug this replaced: a missing Docker install rendered as "Stopped", which is
    /// indistinguishable from a working Docker with nothing running.
    @Test("Docker missing does not masquerade as stopped")
    func dockerMissingIsDistinct() {
        let s = ServicesStatus.unavailable(.dockerMissing)
        #expect(s.displayText == "Docker Desktop not installed")
        #expect(!s.availability.isReady)
        #expect(s.displayText != "Stopped")
    }

    @Test("An unusable project folder is its own state")
    func projectUnusableIsDistinct() {
        let s = ServicesStatus.unavailable(.projectUnusable("no compose file"))
        #expect(s.displayText == "Project folder not set up")
        #expect(!s.availability.isReady)
    }

    @Test("Declared-but-absent services still appear, in compose-file order")
    func allServicesFillsGaps() {
        let s = ServicesStatus(
            services: [ServiceState(name: "postgres", state: "running", health: "healthy", status: "Up")],
            defined: allNames
        )
        let rows = s.allServices
        #expect(rows.map(\.name) == allNames)
        #expect(rows[1].status == "Not created")
        #expect(rows[1].condition == .stopped)
    }
}

// MARK: - SSH reachability classification

@MainActor
@Suite("SSH reachability classification")
struct ClusterReachabilityTests {

    /// Every fixture below except `hostKeyChanged` was captured verbatim from OpenSSH on
    /// this machine, so these assert against real wording rather than an invented format.
    @Test("Successful probe requires the echoed token, not just exit zero")
    func reachableNeedsToken() {
        #expect(HPCManager.classify(succeeded: true,
                                    standardOutput: "engiai-ok\n",
                                    standardError: "") == .reachable)

        // Exit zero with no token means we never reached a shell.
        #expect(HPCManager.classify(succeeded: true,
                                    standardOutput: "",
                                    standardError: "") != .reachable)
    }

    @Test("Unresolvable hostname")
    func hostNotFound() {
        let stderr = "ssh: Could not resolve hostname nonexistent-engiai-host.invalid: nodename nor servname provided, or not known"
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .hostNotFound)
    }

    @Test("Nothing listening on port 22")
    func connectionRefused() {
        let stderr = "ssh: connect to host 127.0.0.1 port 22: Connection refused"
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .connectionRefused)
    }

    @Test("Unreachable network")
    func timedOut() {
        let stderr = "ssh: connect to host 10.255.255.1 port 22: Operation timed out"
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .timedOut)
    }

    @Test("Reachable but key rejected")
    func authenticationFailed() {
        let stderr = "nobody@github.com: Permission denied (publickey)."
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .authenticationFailed)
    }

    @Test("Host not yet in known_hosts")
    func hostKeyUnknown() {
        let stderr = """
        No ED25519 host key is known for github.com and you have requested strict checking.
        Host key verification failed.
        """
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .hostKeyUnknown)
    }

    /// A changed key prints the generic verification failure too, so classification order
    /// decides the answer. Getting this backwards would report a possible interception as
    /// a benign first-time connection.
    @Test("A changed host key is not mistaken for an untrusted one")
    func hostKeyChangedTakesPrecedence() {
        let stderr = """
        @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        @    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @
        @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        IT IS POSSIBLE THAT SOMEONE IS DOING SOMETHING NASTY!
        Host key verification failed.
        """
        #expect(HPCManager.classify(succeeded: false, standardOutput: "", standardError: stderr) == .hostKeyChanged)
    }

    @Test("Unrecognised failure keeps the detail instead of discarding it")
    func unknownFailureCarriesDetail() {
        let result = HPCManager.classify(succeeded: false,
                                         standardOutput: "",
                                         standardError: "ssh: something entirely new",
                                         fallbackDetail: "ssh: something entirely new")
        #expect(result == .failed("ssh: something entirely new"))
        #expect(!result.isConnected)
    }

    @Test("Only a successful probe counts as connected")
    func onlyReachableIsConnected() {
        #expect(ClusterReachability.reachable.isConnected)
        for outcome: ClusterReachability in [.authenticationFailed, .hostKeyUnknown, .hostKeyChanged,
                                             .hostNotFound, .connectionRefused, .timedOut, .failed("x")] {
            #expect(!outcome.isConnected)
            #expect(outcome.condition == .unhealthy)
        }
    }
}

// MARK: - Shell quoting and validation

@MainActor
@Suite("Shell quoting and validation")
struct QuotingTests {

    @Test("Paths with spaces survive as one argument")
    func quotesSpaces() {
        #expect(TerminalLauncher.shellQuoted("/Users/me/My Project") == "'/Users/me/My Project'")
    }

    /// The case that actually matters: a single quote inside the value must not be able to
    /// close the quoting and start a new command.
    @Test("An embedded single quote cannot break out")
    func quotesEmbeddedQuote() {
        #expect(TerminalLauncher.shellQuoted("it's") == #"'it'\''s'"#)
        #expect(TerminalLauncher.shellQuoted("a'; rm -rf /; echo '") == #"'a'\''; rm -rf /; echo '\'''"#)
    }

    @Test("AppleScript literals escape backslashes before quotes")
    func appleScriptEscaping() {
        #expect(TerminalLauncher.appleScriptQuoted(#"say "hi""#) == #"say \"hi\""#)
        #expect(TerminalLauncher.appleScriptQuoted(#"back\slash"#) == #"back\\slash"#)
    }

    /// This value is interpolated into a command that runs as root, so anything other
    /// than a plain username must be rejected before the authorization prompt.
    @Test("Euler usernames accept only plain identifiers",
          arguments: [("gmolinari", true), ("user-1_x", true), ("ABC123", true),
                      ("", false), ("bad name", false), ("a;b", false),
                      ("$(whoami)", false), ("`id`", false), ("a/b", false),
                      ("a|b", false), ("a&&b", false), ("../etc", false)])
    func validatesEulerUser(candidate: String, expected: Bool) {
        #expect(HPCManager.isValidEulerUser(candidate) == expected)
    }

    @Test("The privileged command quotes both the script path and the username")
    func installCommandIsQuoted() {
        let manager = HPCManager(projectDirectory: URL(fileURLWithPath: "/tmp/My Repo"))
        let command = manager.installCommand(eulerUser: "gmolinari")
        #expect(command.contains("'/tmp/My Repo/scripts/install_hpc_broker_macos.sh'"))
        #expect(command.hasSuffix("--euler-user 'gmolinari'"))
    }
}
