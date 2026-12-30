"""VeroDepth: radar-camera metric depth estimation by multi-scale belief verification."""
from .models import VeroDepth, VeroDepthLite, build_model

__version__ = "1.0.0"
__all__ = ["VeroDepth", "VeroDepthLite", "build_model"]
