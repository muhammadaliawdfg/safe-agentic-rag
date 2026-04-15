class SimpleCache:
    def __init__(self):
        self._d = {}

    def set(self, k, v):
        self._d[k] = v

    def get(self, k):
        return self._d.get(k)
