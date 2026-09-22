# Engineer Assistant macOS App

This directory contains the Swift macOS application for launching Engineer Assistant.

## Development Setup

### Prerequisites

1. **macOS 12.0+** (Monterey or later)
2. **Xcode 14.0+** (download from Mac App Store)
3. **Docker Desktop** (must be installed on user's machine)

### Quick Start

1. Open Terminal and navigate to this directory:
   ```bash
   cd macos-app
   ```

2. Open the Xcode project:
   ```bash
   open EngineerAssistant.xcodeproj
   ```

   Or create it by following the steps below.

## Creating the Xcode Project

### Step 1: Create New Project in Xcode

1. Launch Xcode
2. Select **File > New > Project**
3. Choose **macOS > App**
4. Click **Next**
5. Configure your project:
   - **Product Name**: EngineerAssistant
   - **Team**: Your Apple Developer Team (or None for local development)
   - **Organization Identifier**: com.yourname.engineerassistant
   - **Interface**: SwiftUI
   - **Language**: Swift
   - **Use Core Data**: Unchecked
   - **Include Tests**: Checked (optional)
6. Click **Next**
7. Save in: `/Users/gioelemolinari/Desktop/engineer-assistant/macos-app/`

### Step 2: Project Structure

Your project should have this structure:
```
macos-app/
├── EngineerAssistant.xcodeproj/
├── EngineerAssistant/
│   ├── EngineerAssistantApp.swift
│   ├── ContentView.swift
│   ├── Assets.xcassets/
│   └── EngineerAssistant.entitlements
└── README.md (this file)
```

### Step 3: Add Source Files

Copy the provided Swift files into the project:
- `AppDelegate.swift` - Menu bar app lifecycle
- `DockerManager.swift` - Docker operations
- `ServiceMonitor.swift` - Service status monitoring
- `DashboardView.swift` - Main UI (optional for full GUI)

### Step 4: Configure Entitlements

The app needs to run Docker commands, so disable App Sandbox:

1. Select your project in Xcode
2. Select the **EngineerAssistant** target
3. Go to **Signing & Capabilities** tab
4. Remove **App Sandbox** (or set to NO in entitlements file)
5. Add **Network Client** capability if using SwiftUI version

### Step 5: Bundle Resources

Add the docker-compose file as a resource:

1. In Xcode, right-click on **EngineerAssistant** folder
2. Select **Add Files to "EngineerAssistant"...**
3. Navigate to parent directory and select:
   - `docker-compose.mcp.yml`
   - `Dockerfile`
   - `.env.template` (create this from your .env)
4. Check **Copy items if needed**
5. Check **Create folder references** (blue folder icon)
6. Ensure **Add to targets** includes EngineerAssistant

## Next Steps

After creating the project, you'll implement:

1. **Basic Menu Bar App** (start here)
   - Menu bar icon and menu
   - Start/Stop services
   - Open browser

2. **Docker Integration**
   - Check Docker Desktop status
   - Execute docker-compose commands
   - Monitor service health

3. **Service Monitoring** (optional)
   - Real-time service status
   - Log viewing
   - Health checks

4. **Full GUI** (optional)
   - Dashboard with service status
   - Configuration UI
   - Log viewer

## Building & Running

### Development Build

1. Select **Product > Run** (⌘R)
2. The app will launch in development mode
3. Test start/stop functionality

### Release Build

1. Select **Product > Archive**
2. Click **Distribute App**
3. Choose **Copy App** for local distribution
4. Or choose **Developer ID** for public distribution (requires Apple Developer account)

### Create DMG Installer

```bash
# Install create-dmg if not already installed
brew install create-dmg

# Build release version first in Xcode (Product > Archive)
# Then run:
create-dmg \
  --volname "Engineer Assistant" \
  --volicon "EngineerAssistant.icns" \
  --window-pos 200 120 \
  --window-size 600 400 \
  --icon-size 100 \
  --icon "EngineerAssistant.app" 175 120 \
  --app-drop-link 425 120 \
  "EngineerAssistant-1.0.0.dmg" \
  "build/Release/EngineerAssistant.app"
```

## Troubleshooting

### App won't launch Docker
- Ensure App Sandbox is disabled in entitlements
- Check that Docker Desktop is installed
- Verify docker command is in PATH

### Can't find docker-compose.yml
- Check the file is in Bundle Resources build phase
- Verify path in DockerManager.swift

### Permission errors
- The app needs to run outside App Sandbox
- May need to grant Full Disk Access in System Preferences

## Resources

- [Swift Documentation](https://swift.org/documentation/)
- [SwiftUI Tutorials](https://developer.apple.com/tutorials/swiftui)
- [App Distribution Guide](https://developer.apple.com/documentation/xcode/distributing-your-app-for-beta-testing-and-releases)
