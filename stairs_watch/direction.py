"""Decide whether someone is coming down (towards the camera) or going up.

The camera stands at the bottom and looks up the stairs, so a person's box grows
on the way down and shrinks on the way up. Heights are fractions of the frame.
"""
GROW = 1.18
SHRINK = 0.85
NEAR = 0.75
NEAR_LOOKS = 3


class DirectionTracker:
    def __init__(self):
        self.heights = []
        self.lowest = self.highest = None

    def add(self, height):
        """Record one sighting. Return 'down', 'up' or None while undecided."""
        self.heights.append(round(height, 2))
        # Median of three keeps one bad box from deciding.
        recent = sorted(self.heights[-3:])
        value = recent[len(recent) // 2] if len(recent) == 3 else self.heights[-1]
        if len(self.heights) < 2:
            return None
        if self.lowest is None:
            self.lowest = self.highest = self.heights[0]
        if value >= self.lowest * GROW:
            return "down"
        if value <= self.highest * SHRINK:
            return "up"
        # Close to the camera for several looks without shrinking: already at the bottom,
        # so there is no need to wait for the window to end.
        last = self.heights[-NEAR_LOOKS:]
        if len(last) == NEAR_LOOKS and min(last) >= NEAR and last[-1] >= last[0] * 0.95:
            return "down"
        self.lowest, self.highest = min(self.lowest, value), max(self.highest, value)
        return None

    def finish(self):
        """Verdict once the window closes without a clear trend."""
        if not self.heights:
            return "nobody"
        # Someone climbing gets small before leaving the picture. Whoever was
        # last seen filling it has walked past the camera at the bottom.
        return "down" if self.heights[-1] >= NEAR else "unclear"
