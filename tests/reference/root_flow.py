"""Two-tip cross-branch probability flux, per common positive target and proposal factor."""
import math
from scipy.integrate import quad


def flow(src, dst):
    # On either unit branch an A-C-A pair with separation d has relative
    # density exp(d) when the exit rates at A and C differ by one.
    # A conditional JC draw has constant density on both ordered triangles.
    x, y = map(math.exp, (src, dst))

    def average(f):
        return quad(lambda d: 2 * (1 - d) * f(math.exp(d)), 0, 1,
                    points=[src, dst], epsabs=1e-14)[0]

    joint = min(x, y)
    # The time step can leave the destination unchanged by rejection.
    ab = average(lambda z: min(x, z) * min(1, y/z)) + joint * average(lambda z: max(0, 1-z/y))
    # Before a joint move the time step leaves the original triangle unchanged on rejection.
    ba = x * (average(lambda z: min(1, z/x) * min(1, y/z)) +
              min(1, y/x) * average(lambda z: max(0, 1-z/x)))
    # Random node scan: root identity, left or right selected each with probability 1/3.
    return [joint, ab, ba, (ab + joint)/3, (ba + joint)/3, 2*joint/3]


if __name__ == "__main__":
    f = flow(.15, .8)
    b = flow(.8, .15)
    print("kernel", "forward", "backward", "gap", sep="\t")
    for name, u, v in zip(("A", "AB_destination", "BA_source", "scan_AB", "scan_BA", "scan_A"), f, b):
        print(name, u, v, u-v, sep="\t")
    # The other scheduled moves either stay put or change a continuous
    # node time. Their density on this off-diagonal fixed-time slice is zero.
    for name, total in (("default", 32), ("skip_fixed_tips", 24.5)):
        for key, j in (("AB", 3), ("BA", 4), ("A", 5)):
            print(name+"_"+key, 15*f[j]/total, 15*b[j]/total, 15*(f[j]-b[j])/total, sep="\t")
    assert abs(f[3]-b[4]) < 1e-13 and abs(f[4]-b[3]) < 1e-13
    assert abs(f[3]-b[3]) > .01 and f[5] == b[5]
