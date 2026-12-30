"""VeroDepth and VeroDepth-Lite: single-frame radar-camera metric depth by multi-scale belief verification."""
import torch
from torch import nn
from torchvision.models import resnet34

from .belief import DepthBelief
from .layers import AxialAttention, ConvNormAct, ResidualBlock, resize
from .radar import RadarReturnEncoder
from .ray_encoding import CameraRays, RayInjection
from .readout import ConvexUpsamplingReadout, FullResolutionReadout
from .verification import BeliefVerification

RAY_PERIODS = (2., 4., 8., 16., 32., 64., 128., 256.)


class ImageEncoder(nn.Module):
    """ResNet-34 trunk; returns features at strides 2, 4, 8, 16 and 32."""

    def __init__(self):
        super().__init__()
        net = resnet34(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x):
        c2 = self.relu(self.bn1(self.conv1(x)))
        c4 = self.layer1(self.maxpool(c2))
        c8 = self.layer2(c4)
        c16 = self.layer3(c8)
        return c2, c4, c8, c16, self.layer4(c16)


class GlobalContext(nn.Module):
    """Transformer over all 1/32-scale cells, added back to the encoder output."""

    def __init__(self, in_channels=512, channels=256, heads=8, ffn_channels=512, layers=2, ray_channels=34):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels, channels, 1)
        self.ray = RayInjection(ray_channels, channels)
        layer = nn.TransformerEncoderLayer(channels, heads, ffn_channels, dropout=0., batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.proj_out = nn.Conv2d(channels, in_channels, 1)

    def forward(self, x, rays):
        c = self.ray(self.proj_in(x), rays)
        b, ch, h, w = c.shape
        c = self.encoder(c.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, ch, h, w)
        return x + self.proj_out(c)


class DecoderStage(nn.Module):
    """Upsample, concatenate the encoder skip, fuse, add the ray encoding and optionally apply axial attention."""

    def __init__(self, in_channels, out_channels, ray_channels=34, axial_heads=None):
        super().__init__()
        self.fuse = ConvNormAct(in_channels, out_channels)
        self.refine = ResidualBlock(out_channels)
        self.ray = RayInjection(ray_channels, out_channels)
        self.axial = AxialAttention(out_channels, axial_heads) if axial_heads else None

    def forward(self, x, skip, rays):
        if skip is not None:
            x = torch.cat([resize(x, skip.shape[-2:]), skip], 1)
        x = self.ray(self.refine(self.fuse(x)), rays)
        return self.axial(x) if self.axial is not None else x


class VeroDepthBase(nn.Module):
    """Shared network up to the verified 1/4-scale depth belief.

    Inputs: RGB image (B, 3, H, W) in [0, 255]; radar points (B, N, 3) as (u, v, camera-Z in m) in image pixels;
    point mask (B, N); pinhole intrinsics (B, 3, 3) of the given image. Output: metric camera-Z depth (B, 1, H, W).
    """

    VERIFIED_STAGES = ('stride16', 'stride8')

    def __init__(self, min_depth=0.5, max_depth=120.0, depth_bins=128,
                 decoder_channels=(256, 256, 160, 128), axial_heads=4,
                 context_channels=256, context_heads=8, context_ffn_channels=512, context_layers=2,
                 radar_channels=128, radar_heads=4, radar_ffn_channels=256, radar_layers=1,
                 grid_channels=64, query_channels=16, elevation_knots=21, elevation_range=(-8.0, 6.0),
                 ray_periods=RAY_PERIODS, reference_focal=1266.0):
        super().__init__()
        self.ray_periods = tuple(float(p) for p in ray_periods)
        self.reference_focal = float(reference_focal)
        ray_ch = 2 + 4 * len(self.ray_periods)
        c32, c16, c8, c4 = decoder_channels
        self.quarter_channels = c4
        self.register_buffer('pixel_mean', torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer('pixel_std', torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)
        self.image_encoder = ImageEncoder()
        self.radar_encoder = RadarReturnEncoder(radar_channels, radar_heads, radar_ffn_channels, radar_layers,
                                                min_depth=min_depth, max_depth=max_depth)
        self.global_context = GlobalContext(512, context_channels, context_heads, context_ffn_channels,
                                            context_layers, ray_ch)
        self.decoder = nn.ModuleDict(dict(
            stride32=DecoderStage(512, c32, ray_ch),
            stride16=DecoderStage(c32 + 256, c16, ray_ch, axial_heads),
            stride8=DecoderStage(c16 + 128, c8, ray_ch, axial_heads),
            stride4=DecoderStage(c8 + 64, c4, ray_ch)))
        self.belief = DepthBelief(c32, dict(stride16=c16, stride8=c8, stride4=c4), depth_bins, min_depth, max_depth)
        self.verification = nn.ModuleDict({
            s: BeliefVerification(c, depth_bins, grid_channels, query_channels, radar_channels,
                                  elevation_knots, elevation_range)
            for s, c in zip(self.VERIFIED_STAGES, (c16, c8))})

    @property
    def depth_range(self):
        return self.belief.min_depth, self.belief.max_depth

    def quarter_belief(self, image, points, point_mask, intrinsics):
        """Returns the 1/4-scale features, the expected normalised log depth there, and shared inputs."""
        hw = tuple(image.shape[-2:])
        rays = CameraRays(intrinsics, hw, self.ray_periods, self.reference_focal)
        radar = self.radar_encoder(points, point_mask, intrinsics)
        x = (image.float() / 255. - self.pixel_mean) / self.pixel_std
        c2, c4, c8, c16, c32 = self.image_encoder(x)
        d = self.decoder['stride32'](self.global_context(c32, rays), None, rays)
        belief = self.belief.initial(d)
        for stage, skip in zip(self.VERIFIED_STAGES, (c16, c8)):
            d = self.decoder[stage](d, skip, rays)
            belief = self.belief.propagate(belief, d, stage)
            belief = self.verification[stage](d, belief, radar, hw, intrinsics, self.belief)
            d = self.belief.feed_back(d, belief, stage)
        d = self.decoder['stride4'](d, c4, rays)
        belief = self.belief.propagate(belief, d, 'stride4')
        d = self.belief.feed_back(d, belief, 'stride4')
        return d, self.belief.expectation(belief), dict(image=x, stride2=c2, rays=rays, hw=hw)


class VeroDepth(VeroDepthBase):
    """VeroDepth with a full-resolution residual readout."""

    def __init__(self, stride2_channels=64, readout_channels=48, readout_hidden_channels=32, **kwargs):
        super().__init__(**kwargs)
        ray_ch = 2 + 4 * len(self.ray_periods)
        self.decoder['stride2'] = DecoderStage(self.quarter_channels + 64, stride2_channels, ray_ch)
        self.readout = FullResolutionReadout(stride2_channels, readout_channels, readout_hidden_channels, ray_ch)

    def forward(self, image, points, point_mask, intrinsics):
        d, expectation, shared = self.quarter_belief(image, points, point_mask, intrinsics)
        d = self.decoder['stride2'](d, shared['stride2'], shared['rays'])
        z = self.readout(d, shared['image'], expectation, shared['hw'], shared['rays'])
        return self.belief.to_depth(z)


class VeroDepthLite(VeroDepthBase):
    """VeroDepth-Lite: the readout runs at 1/4 scale and is upsampled by learned convex combination."""

    def __init__(self, residual_hidden_channels=64, mask_hidden_channels=128, upsample_factor=4, **kwargs):
        super().__init__(**kwargs)
        self.readout = ConvexUpsamplingReadout(self.quarter_channels, residual_hidden_channels,
                                               mask_hidden_channels, upsample_factor)

    def forward(self, image, points, point_mask, intrinsics):
        d, expectation, shared = self.quarter_belief(image, points, point_mask, intrinsics)
        return self.belief.to_depth(self.readout(d, expectation, shared['hw']))
