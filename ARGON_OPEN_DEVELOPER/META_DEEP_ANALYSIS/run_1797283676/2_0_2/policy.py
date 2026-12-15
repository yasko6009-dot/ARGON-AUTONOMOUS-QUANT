def decide(z):
    s = (-3) * z[23] + (1) * z[14]
    return 1 if s >= 75 else (-1 if s <= -75 else 0)
