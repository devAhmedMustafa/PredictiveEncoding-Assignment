class Quantizer:
    def __init__(self, min_value, max_value, k=2):
        self.k = k
        self.min_value = min_value
        self.max_value = max_value
        self.levels = 2 ** k
        self.step = (max_value - min_value) / self.levels
        self.table = self.initialize_table()

    def initialize_table(self):
        table = []
        temp_min = self.min_value
        for i in range(self.levels):
            table.append((temp_min, temp_min + self.step))
            temp_min += self.step   
        return table

    def to_binary(self, index):
        return format(index, f'0{self.k}b')

    def quantize(self, error_value):
        for i, interval in enumerate(self.table):
            if interval[0] <= error_value < interval[1]:
                return i, self.to_binary(i)
            if i == self.levels - 1:
                if interval[0] <= error_value <= interval[1]:
                    return i, self.to_binary(i)

        return -1, None

    def inverse_quantize(self, index):
        low, high = self.table[index]
        mid = (low + high) / 2
        return mid
