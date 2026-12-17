"""DeepDive: Zero-prior full-duplex local visual Web control engine for Apple Silicon."""

from .duplex.agent_server import DuplexAgentServer
from .duplex.browser_node import DuplexBrowserNode
from .recorder import VideoRecorder
from .screencast import ScreencastEngine
from .vlm import DEFAULT_MODEL_ID, LocalVLMEngine

__all__ = [
    "DEFAULT_MODEL_ID",
    "DuplexAgentServer",
    "DuplexBrowserNode",
    "LocalVLMEngine",
    "ScreencastEngine",
    "VideoRecorder",
]
__version__ = "0.1.0"
