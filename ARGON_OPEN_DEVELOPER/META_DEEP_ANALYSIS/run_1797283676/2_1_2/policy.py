def decide(z):
    s = (2) * z[23] + (-2) * z[24]
    return 1 if s >= 30 else (-1 if s <= -30 else 0)
