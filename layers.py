import neuron
import random
from der import *


class Layer:
    def __init__(self,input_size,neurons,activation):
        
        self.input_size=input_size
        self.neurons=neurons
        self.activation=activation
        self.layer=self.gen_neurons()

    def gen_weights_bias(self):

        w=[]

        b=0

        for i in range(self.input_size):
            w.append(random.random())
        
        return w,b
    
    def gen_neurons(self):
        layer=[]
        for n in range(self.neurons):
            weights,bias=self.gen_weights_bias()

            neon=neuron.Neuron(weights,bias)
            layer.append(neon)

        #returns a layer of neurons with weights bias and activation

        return layer

    def sum(self,input):

        # layer=[Neuron,Neuron,Neuron,....]
        #input=[float,float,float,.....]

        sum=[]
        for neuron in self.layer:
            sum.append(neuron.sum(input))


        #sum=[float,float,float,float]
        
        return sum

    def activate(self,value):
        if self.activation=="relu":
            return self.relu(value)

    def relu(self,value):
        if value<0:
            return 0
        else:
            return value
    

    def forward(self,input):
        #input=[float,float,float,float]

        sum=self.sum(input)
        #sum=[float,float,float]
        activated=[]

        for s in sum:
            
            activated.append(self.activate(s))
        return activated

    def caculate_output_deltas(self,ypred,y,zf,outputstatus):
        deltas=[]
        for neuron in range(len(self.layer)):
                deltas.append(2*(ypred[neuron]-y[neuron])*RELUDER(zf[neuron]))

        return deltas
    def caculate_gradients(self,deltas,activated_values):
        gradients=[]
        for neuron in range(len(self.layer)):
            g=[]
            for weights in range(len(self.layer[neuron].weights)):
                #print(len(activated_values))
                grad=deltas[neuron]*activated_values[weights]
                g.append(grad)
            gradients.append(g)
        return gradients

    def apply_gradients_weights(self,grad,lr):
        for neuron in range(len(self.layer)):
            for weight in range(len(self.layer[neuron].weights)):
                old=self.layer[neuron].weights[weight]
                newweight=old-(lr*grad[neuron][weight])
                self.layer[neuron].weights[weight]=newweight
    def apply_gradients_bias(self,delt,lr):
        for neuron in range(len(self.layer)):
            self.layer[neuron].bias=self.layer[neuron].bias-(lr*delt[neuron])

    def caculate_deltas(self,next_deltas,next_layer,preactivations):
        deltas=[]
        for neuron in range(len(self.layer)):
            weighted_delta_sum=0
            for next in range(len(next_layer.layer)):
                weighted_delta_sum+=next_deltas[next]*next_layer.layer[next].weights[neuron]
                #print(len(next_deltas),len(next_layer.layer))
            deltasi=weighted_delta_sum*RELUDER(preactivations[neuron])
            deltas.append(deltasi)
        return deltas
