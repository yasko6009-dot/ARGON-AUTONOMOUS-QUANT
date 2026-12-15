def decide(z):
    s = (3) * z[23] + (-3) * z[25]
    return 1 if s >= 100 else (-1 if s <= -100 else 0)
