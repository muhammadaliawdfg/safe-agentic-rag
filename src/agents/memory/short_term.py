class ShortTermMemory:
    def __init__(self, max_len=20):
        self._buf = []
        self.max_len = max_len

    def add(self, item):
        self._buf.append(item)
        if len(self._buf) > self.max_len:
            self._buf.pop(0)

    def get(self):
        return list(self._buf)
