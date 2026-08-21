"""
Maps classified emotions to smart-lighting states (RGB color + brightness
+ transition speed), simulating how a real smart bulb/strip (e.g. via
Philips Hue or a WS2812 LED controller) would respond to detected mood.
"""

LIGHTING_STATES = {
    "Happy":     {"rgb": (255, 200, 60),  "brightness": 90, "transition": "fast",   "effect": "warm glow"},
    "Sad":       {"rgb": (70, 90, 160),   "brightness": 40, "transition": "slow",   "effect": "dim blue wash"},
    "Angry":     {"rgb": (220, 40, 40),   "brightness": 75, "transition": "fast",   "effect": "pulsing red"},
    "Surprised": {"rgb": (255, 255, 255), "brightness": 100, "transition": "instant", "effect": "bright flash"},
    "Neutral":   {"rgb": (200, 200, 190), "brightness": 60, "transition": "medium", "effect": "soft white"},
    "Fear":      {"rgb": (140, 60, 180),  "brightness": 50, "transition": "slow",   "effect": "dim violet"},
}


class LightingController:
    """Simulated smart-lighting controller. Swap `apply_state` for a real
    Philips Hue / WLED API call to control physical hardware."""

    def __init__(self):
        self.current_state = None

    def get_state(self, emotion):
        return LIGHTING_STATES.get(emotion, LIGHTING_STATES["Neutral"])

    def apply_state(self, emotion):
        state = self.get_state(emotion)
        self.current_state = state
        r, g, b = state["rgb"]
        print(
            f"  -> Lighting: RGB({r},{g},{b}) | Brightness {state['brightness']}% "
            f"| {state['transition']} transition | \"{state['effect']}\""
        )
        return state
