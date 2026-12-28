"""Look at what a network writes:   python3 sample.py [weights.npz]"""
import sys
import corpus as C, network as N, judge as J

f = sys.argv[1] if len(sys.argv) > 1 else C.HERE + '/weights/gothic-four.npz'
w = N.weights(N.load(f), True)
print(f)
print(J.report(N.write_rooms(w, 4000, 13)))
for g, a, o in N.write_rooms(w, 20, 17):
    adj = '' if a < 0 else C.ADJECTIVES[a]['name'] if a < len(C.ADJECTIVES) else 'ODD'
    print('  ', C.show(o, adj, C.NAMES[g].upper()))
