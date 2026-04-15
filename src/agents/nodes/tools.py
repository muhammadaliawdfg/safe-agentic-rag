def web_search(query: str):
    return []

def calculator(expr: str):
    try:
        return eval(expr, { })
    except Exception:
        return None
