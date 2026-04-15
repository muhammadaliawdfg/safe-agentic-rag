import logging

def get_logger(name=__name__):
    l = logging.getLogger(name)
    if not l.handlers:
        h = logging.StreamHandler()
        l.addHandler(h)
    return l
