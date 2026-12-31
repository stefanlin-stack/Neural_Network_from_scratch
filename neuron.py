import math
from statistics import mean

class Neuron:

    def __init__(self,weights,bias):

        self.weights=weights
        self.bias=bias


    def sum(self,input):
        #input has to be a list ex: [1,2,3]
        s=0

        for i in range(len(input)):
            s+=input[i]*self.weights[i]
        s+=self.bias

        #s is a float value
        return s
