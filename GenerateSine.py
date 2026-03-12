import numpy as np
from scipy.io import wavfile

fs = 32000

f = 200
t = 10

samples = np.linspace(0, t, int(fs*t), endpoint=False)

signal = np.sin(2 * np.pi * 2000 * samples)

signal += np.sin(2 * np.pi * 4000 * samples)

signal += np.sin(2 * np.pi * 6000 * samples)

signal += np.sin(2 * np.pi * 7000 * samples)

signal += np.sin(2 * np.pi * 7500 * samples)

signal += np.sin(2 * np.pi * 8000 * samples)

signal += np.sin(2 * np.pi * 8500 * samples)

signal += np.sin(2 * np.pi * 9000 * samples)

signal += np.sin(2 * np.pi * 10000 * samples)

signal += np.sin(2 * np.pi * 11000 * samples)

signal += np.sin(2 * np.pi * 12000 * samples)

print(signal)
multiplier = np.abs(np.sin(2 * np.pi * 2 * samples))
print(multiplier)
signal *= multiplier*500
print(signal)
signal = np.int16(signal)
#signal = np.tile(signal, (2, 1)).transpose()
print(signal)
wavfile.write(f"sin{f}_combo.wav", fs, signal)
