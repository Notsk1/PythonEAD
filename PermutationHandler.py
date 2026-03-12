import random

class PermutationHandler:

    def __init__(self):
        self.three_permutation = [
            ['bottle', 'frisbee', 0, 0, 0, 0, 0, 'mouse', 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 'bottle', 0, 0, 0, 0, 'frisbee', 0, 0, 'spoon', 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 'cup', 0, 0, 'bottle', 0, 0, 'bowl'],
            [0, 0, 0, 'bottle', 0, 0, 0, 0, 0, 0, 'cup', 0, 0, 0, 'bowl'],
            [0, 0, 0, 0, 0, 0, 'frisbee', 0, 'spoon', 0, 'cup', 0, 0, 0, 0],
            [0, 0, 'mouse', 0, 0, 0, 0, 'bottle', 0, 0, 0, 'book', 0, 0, 0],
            [0, 'cup', 0, 0, 0, 0, 0, 0, 0, 0, 'frisbee', 0, 0, 'bottle', 0],
            [0, 0, 0, 0, 'mouse', 0, 'bottle', 0, 0, 0, 0, 0, 0, 0, 'banana'],
            [0, 0, 0, 'frisbee', 0, 0, 0, 0, 'bottle', 'spoon', 0, 0, 0, 0, 0],
            ['cup', 0, 'bowl', 0, 0, 0, 'mouse', 0, 0, 0, 0, 0, 0, 0, 0]
        ]
        self.five_permutations = [
            [0, 0, 0, 'mouse', 0, 0, 'apple', 'spoon', 0, 0, 0, 'bottle', 'cup', 0, 0],
            ['cup', 0, 0, 0, 0, 'banana', 'frisbee', 0, 'mouse', 0, 0, 'book', 0, 0, 0],
            [0, 0, 0, 'cup', 0, 0, 'mouse', 'apple', 0, 'book', 0, 'bowl', 0, 0, 0],
            [0, 0, 0, 'bottle', 'book', 0, 0, 0, 'banana', 0, 0, 0, 'frisbee', 'mouse', 0],
            [0, 0, 0, 'frisbee', 'apple', 'spoon', 0, 0, 0, 'book', 0, 0, 'cup', 0, 0],
            [0, 'banana', 0, 'bottle', 'spoon', 0, 'cup', 0, 0, 0, 0, 0, 0, 'book', 0],
            ['frisbee', 0, 0, 0, 0, 'spoon', 0, 0, 0, 0, 'bottle', 0, 'apple', 'book', 0],
            [0, 'book', 0, 0, 'bowl', 0, 0, 0, 0, 'spoon', 0, 0, 0, 'frisbee', 'apple'],
            [0, 'frisbee', 0, 'mouse', 0, 'bottle', 0, 0, 0, 0, 0, 0, 'spoon', 0, 'apple'],
            [0, 'book', 0, 0, 0, 0, 0, 0, 'spoon', 0, 'apple', 0, 'bottle', 0, 'banana']
        ]
        self.seven_permutations = [
            [0, 'bowl', 'cup', 0, 'apple', 0, 'mouse', 0, 'banana', 'book', 0, 0, 0, 0, 'spoon'],
            [0, 0, 0, 0, 'bowl', 0, 'banana', 'bottle', 'mouse', 'apple', 0, 'cup', 'book', 0, 0],
            ['cup', 0, 'mouse', 'frisbee', 0, 0, 'book', 0, 'bottle', 0, 0, 0, 'apple', 0, 'bowl'],
            ['cup', 0, 0, 0, 'apple', 'banana', 0, 'frisbee', 0, 0, 'bowl', 'bottle', 0, 'book', 0],
            [0, 'bottle', 0, 'frisbee', 0, 0, 'spoon', 'bowl', 'apple', 0, 0, 0, 0, 'banana', 'book'],
            ['banana', 0, 'book', 'cup', 0, 0, 'frisbee', 'apple', 0, 0, 0, 0, 0, 'spoon', 'mouse'],
            [0, 0, 0, 'bowl', 0, 'bottle', 0, 'cup', 'apple', 'spoon', 0, 'banana', 0, 'mouse', 0],
            ['cup', 'frisbee', 0, 0, 'banana', 'mouse', 'book', 0, 'apple', 0, 0, 'bowl', 0, 0, 0],
            [0, 'spoon', 'apple', 0, 'banana', 'bottle', 0, 'book', 'mouse', 'frisbee', 0, 0, 0, 0, 0],
            [0, 'bowl', 'book', 'bottle', 0, 'frisbee', 'cup', 0, 0, 0, 'apple', 0, 'spoon', 0, 0]
        ]
        self.nine_permutations = [
            ['book', 'bottle', 0, 0, 'spoon', 'apple', 'bowl', 0, 0, 'mouse', 0, 'cup', 'banana', 'frisbee', 0],
            ['bottle', 'banana', 'apple', 'bowl', 0, 0, 0, 'mouse', 0, 'book', 0, 'cup', 'frisbee', 'spoon', 0],
            ['apple', 'bowl', 0, 'cup', 'book', 0, 'frisbee', 'banana', 0, 0, 0, 0, 'mouse', 'bottle', 'spoon'],
            ['cup', 'frisbee', 'apple', 0, 0, 'banana', 'spoon', 0, 'book', 'mouse', 0, 'bowl', 0, 'bottle', 0],
            ['banana', 0, 'book', 0, 'spoon', 'frisbee', 0, 'bowl', 0, 'bottle', 'mouse', 0, 'cup', 'apple', 0],
            [0, 'spoon', 'bottle', 'frisbee', 'cup', 0, 0, 0, 0, 'book', 'apple', 'mouse', 'banana', 'bowl', 0],
            [0, 0, 'cup', 0, 'mouse', 0, 'frisbee', 'bowl', 'spoon', 0, 0, 'bottle', 'banana', 'book', 'apple'],
            [0, 'banana', 'book', 'cup', 'mouse', 'spoon', 0, 0, 0, 0, 'apple', 'frisbee', 'bowl', 0, 'bottle'],
            ['cup', 'mouse', 'book', 0, 0, 'bottle', 'apple', 0, 0, 'spoon', 0, 'frisbee', 'bowl', 'banana', 0],
            ['banana', 0, 'cup', 'bottle', 'mouse', 'book', 'frisbee', 0, 'spoon', 0, 'bowl', 0, 0, 'apple', 0]
        ]
    
    def get_three(self):
        idx = random.randint(0, 9)
        return self.three_permutation[idx], idx
    
    def get_five(self):
        idx = random.randint(0, 9)
        return self.five_permutations[idx], idx
    
    def get_seven(self):
        idx = random.randint(0, 9)
        return self.seven_permutations[idx], idx
    
    def get_nine(self):
        idx = random.randint(0, 9)
        return self.nine_permutations[idx], idx