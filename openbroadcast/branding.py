"""Single place for product naming. Change these to rebrand the whole app."""

APP_NAME = "OpenBroadcast"
APP_ID = "openbroadcast"
APP_VERSION = "1.1.13"
APP_DESCRIPTION = "AI-powered camera, microphone and speaker effects for AMD (and any) GPUs"
ORG_NAME = "OpenBroadcast"

# Names used for the virtual devices the app exposes / looks for
VIRTUAL_CAMERA_NAME = f"Camera ({APP_NAME})"
VIRTUAL_MIC_NAME = f"Microphone ({APP_NAME})"
VIRTUAL_SPEAKER_NAME = f"Speakers ({APP_NAME})"

# MCP gateway identity (agents check this name before trusting the endpoint)
MCP_SERVER_NAME = "openbroadcast"
MCP_DEFAULT_PORT = 18100
MCP_PORT_RANGE = range(18100, 18110)

ACCENT = "#e8323c"
