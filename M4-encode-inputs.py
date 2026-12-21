
import numpy as np

t = 200
x = np.arange(t)
input_sin = np.sin(x)
T = 5
threshold = 0.35  # (for delta coding)
sigma = 0.2 # (for population coding)
population = 10

def rate_encode(value):
    prob = (1 + value)/2
    return (np.random.rand(T) < prob).astype(int)

def rate_decode(val_arr):
    return 2*np.sum(val_arr)/T - 1

def delta_encode(i_in):
    reference = i_in[0]
    encoded = {}
    for val in i_in:
        if val - reference > threshold:
            spike = 1
            reference = val
        elif val - reference < -threshold:
            spike = -1
            reference = val
        else:
            spike = 0
        encoded.update({val: spike})
    return encoded

def delta_decode(encoded_dict):
    decoded = {}
    reference = list(encoded_dict.values())[0]
    for key, val in encoded_dict.items():
        if val > 0:
            decoded.update({key: reference + threshold})
            reference = reference + threshold
        elif val < 0:
            decoded.update({key: reference - threshold})
            reference = reference - threshold
        else:
            decoded.update({key: reference})

    return decoded

def population_encode(i_in):
    centres = np.linspace(round(min(i_in)), round(max(i_in)), population)
    encoded = {}
    for value in i_in:
        strength = np.exp(-(value - centres)**2 / (2 * sigma**2))
        encoded.update({value: (np.random.rand(population, T) < strength[:, None]).astype(int)})
    return encoded

def population_decode(i_in, encoded_dict):
    # centre-of-mass decoding: average of the neurons' preferred values,
    # weighted by how many times each one spiked
    decoded = {}
    centres = np.linspace(round(min(i_in)), round(max(i_in)), population)
    for key, val in encoded_dict.items():
        counts = val.sum(axis=1)
        if counts.sum() == 0:
            decoded.update({key: np.nan})  # no spikes in the window: nothing to decode
        else:
            decoded.update({key: np.sum(counts * centres) / counts.sum()})
    return decoded

def encode(i_in, method):
    encoded = dict()
    for val in i_in:
        encoded.update({val: method(val)})
    return encoded

def decode(encoded_dict, method):
    decoded = dict()
    for val, encoding in encoded_dict.items():
        decoded.update({val: method(encoding)})
    return decoded


def main():
    method_in = rate_encode
    method_out = rate_decode

    # rate encode
    in_dict = encode(input_sin, method_in)
    print("Rate encode:")
    print(in_dict)
    # rate decode
    out_dict = decode(in_dict, method_out)
    print("Rate decode:")
    print(out_dict)

    # delta encode
    in_dict_delta = delta_encode(input_sin)
    print("Delta encode:")
    print(in_dict_delta)
    # delta decode
    out_dict_delta = delta_decode(in_dict_delta)
    print("Delta decode:")
    print(out_dict_delta)

    # population encode
    in_dict_pop = population_encode(input_sin)
    print("Population encode:")
    print(in_dict_pop)
    # population decode
    out_dict_pop = population_decode(input_sin, in_dict_pop)
    print("Population decode:")
    print(out_dict_pop)


if __name__ == "__main__":
    main()
