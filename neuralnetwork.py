from layers import *
from statistics import mean
from der import *
x=[[1,2,3],[4,5,6],[7,8,9]]
y=[[6],[15],[24]]

class Neural_Network:
    def __init__(self,layers,cost):
        self.layers=layers
        self.cost=cost
        self.preactivations=[]
        self.postactivations=[]
        self.lr=0.001

    def forward(self,input):
        data=input
        #data list of floats
        for layer in range(len(self.layers)):
            #data list of floats the same amount as the neurons in that list
            
            
            self.preactivations.append(self.layers[layer].sum(data))
            self.postactivations.append(self.layers[layer].forward(data))
            data=self.layers[layer].forward(data)
            #print(self.preactivations,self.postactivations)

        return data

    def costings(self,ypred,expected):
        if self.cost=='mse':
            cost=self.MSE(ypred,expected)

        return cost
    
    def MSE(self,ypred,expected):
        mse=mean((y-e)**2 for y,e in zip(ypred,expected))
        return mse



    def backprop(self,ypred,y,input):
        deltas=[]
        delta=self.layers[-1].caculate_output_deltas(ypred,y,self.preactivations[-1],True)
        deltas.append(delta)
        for layer in range(len(self.layers)):
            current_layer=len(self.layers)-layer-1
            #print(current_layer)
            if current_layer!=len(self.layers)-1:
                delta=self.layers[current_layer].caculate_deltas(delta,self.layers[current_layer+1],self.preactivations[current_layer])
                deltas.append(delta)

        #print(deltas)
        gradients=self.get_gradients(deltas,input)
        self.apply_gradients(gradients,deltas)


    def get_gradients(self,deltas,input):
        gradients=[]
        
        for layer in range(len(self.layers)):
            current_layer=len(self.layers)-layer-1
            if current_layer==0:
                activation=input
            else:
                activation=self.postactivations[current_layer-1]
            
            grad=self.layers[current_layer].caculate_gradients(deltas[layer],activation)
            gradients.append(grad)

        return gradients

    def apply_gradients(self,gradients,deltas):
        for layer in range(len(self.layers)):
            current_layer=len(self.layers)-layer-1
            self.layers[current_layer].apply_gradients_weights(gradients[layer],self.lr)
            self.layers[current_layer].apply_gradients_bias(deltas[layer],self.lr)
            
        #print("zf: ",self.layers[-1].sum(self.postactivations[len(self.postactivations)-2]))
   
        #for i in range(len(self.layers)):
            #current_layer=self.layers[len(self.layers)-1-i]
            #print(current_layer)

    def forward_pass(self,input,expected):
        self.preactivations=[]
        self.postactivations=[]
        overcost=0
        for i in range(len(input)):

            ypred=self.forward(input[i])
            print("y predictions: ",ypred)
            cost=self.costings(ypred,expected[i])
            overcost+=cost
            self.backprop(ypred,expected[i],input[i])

        averagecost=overcost/len(input)
        print("average cost: ",averagecost)
        return averagecost