def decide(z):
    s = (2) * z[22] + (-2) * z[25]
    return 1 if s >= 75 else (-1 if s <= -75 else 0)
