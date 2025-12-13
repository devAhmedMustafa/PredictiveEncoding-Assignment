# Quantizer.py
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
                return i
            if i == self.levels - 1:
                if interval[0] <= error_value <= interval[1]:
                    return i
        return 0

    def inverse_quantize(self, index):
        low, high = self.table[index]
        mid = (low + high) / 2
        return mid

    def display_quantization_table(self):
        """Display the quantization table with all required information"""
        print(f"\n{'='*60}")
        print(f"UNIFORM QUANTIZER TABLE (k={self.k} bits, {self.levels} levels)")
        print(f"Range: [{self.min_value:.2f}, {self.max_value:.2f}]")
        print(f"Step Size: {self.step:.4f}")
        print(f"{'='*60}")
        print(f"{'Index':^8} | {'Binary':^8} | {'Range':^25} | {'De-quantized':^12}")
        print(f"{'-'*8}|{'-'*9}|{'-'*27}|{'-'*14}")
        
        for i, (low, high) in enumerate(self.table):
            binary = self.to_binary(i)
            dequantized = self.inverse_quantize(i)
            range_str = f"[{low:7.4f}, {high:7.4f})"
            print(f"{i:^8} | {binary:^8} | {range_str:^25} | {dequantized:^12.4f}")
        print(f"{'='*60}")