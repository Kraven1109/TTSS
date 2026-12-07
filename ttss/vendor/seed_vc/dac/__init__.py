__version__ = "1.0.0"

# preserved here for legacy reasons
__model_version__ = "latest"

try:
    import audiotools
    audiotools.ml.BaseModel.INTERN += ["dac.**"]
    audiotools.ml.BaseModel.EXTERN += ["einops"]
except Exception:
    pass


from . import nn
from . import model
try:
    from . import utils
except Exception:
    pass
from .model import DAC
from .model import DACFile
