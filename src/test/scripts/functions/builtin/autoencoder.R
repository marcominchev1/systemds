#-------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
#-------------------------------------------------------------

# Reference implementation of the N-layer autoencoder builtin.
# The network m -> h1 -> ... -> hL -> ... -> h1 -> m is trained with minibatch SGD
# (squared loss, momentum, step decay per epoch) on the z-transformed, shuffled rows of X.
# The bottleneck layer is linear, the output layer uses out_act, all others use act.
#
# Arguments: input dir, act, out_act, epochs, batch size, step, decay, momentum, output dir
# Inputs: X, hidden (layer sizes), W_rand (initial matrices stacked by rows), order_rand
# Outputs: W1..W<2L>, b1..b<2L>, HIDDEN, H1 (output of the first layer), loss (final squared loss)

args <- commandArgs(TRUE)
library("Matrix")

inDir = args[1]
act = args[2]
out_act = args[3]
epochs = as.integer(args[4])
batch = as.integer(args[5])
step = as.double(args[6])
decay = as.double(args[7])
mu = as.double(args[8])
outDir = args[9]

readIn = function(name) as.matrix(readMM(paste(inDir, name, ".mtx", sep="")))

# activation value and its derivative w.r.t. the pre-activation
activate = function(Z, f) {
  if( f == "tanh" ) { Y = tanh(Z); return(list(Y, 1 - Y^2)) }
  if( f == "sigmoid" ) { Y = 1 / (1 + exp(-Z)); return(list(Y, Y * (1 - Y))) }
  if( f == "relu" ) return(list(pmax(Z, 0), (Z > 0) * 1))
  list(Z, matrix(1, nrow(Z), ncol(Z)))
}

layerActivation = function(k, L, K) {
  if( k == K ) return(out_act)
  if( k == L ) return("none")
  act
}

# returns the layer outputs A[[k]] (A[[1]] = input) and derivatives D[[k]] of layer k
forward = function(X, W, b) {
  K = length(W)
  A = list(X)
  D = list()
  for( k in 1:K ) {
    Z = A[[k]] %*% t(W[[k]]) + matrix(1, nrow(X), 1) %*% t(b[[k]])
    r = activate(Z, layerActivation(k, L, K))
    A[[k+1]] = r[[1]]
    D[[k]] = r[[2]]
  }
  list(A, D)
}

X = readIn("X")
hidden = as.integer(readIn("hidden"))
order_rand = readIn("order_rand")
n = nrow(X)
L = length(hidden)
K = 2 * L
sizes = c(ncol(X), hidden, rev(hidden)[-1], ncol(X))

# shuffle rows: row i of the training data is row perm[i] of X
perm = order(order_rand[,1])
X = X[perm, , drop=FALSE]

sds = apply(X, 2, sd)
sds[sds < 1e-12] = 1
X = sweep(sweep(X, 2, colMeans(X), "-"), 2, sds, "/")

# Glorot uniform initialization from the given [-1,1] matrices, zero biases;
# W_rand holds the K matrices stacked by rows (zero-padded on the right)
W_all = readIn("W_rand")
rowEnd = cumsum(sizes[-1])
W = list(); b = list(); VW = list(); Vb = list()
for( k in 1:K ) {
  Wr = W_all[(rowEnd[k] - sizes[k+1] + 1):rowEnd[k], 1:sizes[k], drop=FALSE]
  W[[k]] = sqrt(6 / (sizes[k] + sizes[k+1])) * Wr
  b[[k]] = matrix(0, sizes[k+1], 1)
  VW[[k]] = 0 * W[[k]]
  Vb[[k]] = 0 * b[[k]]
}

for( epoch in seq_len(epochs) ) {
  for( beg in seq(1, n, by=batch) ) {
    Xb = X[beg:min(beg + batch - 1, n), , drop=FALSE]
    fw = forward(Xb, W, b)
    A = fw[[1]]; D = fw[[2]]
    # gradient of 0.5*||A_K+1 - Xb||^2 w.r.t. the pre-activation of the last layer
    G = (A[[K+1]] - Xb) * D[[K]]
    lr = step / nrow(Xb)
    for( k in K:1 ) {
      gW = t(G) %*% A[[k]]
      gb = matrix(colSums(G), ncol=1)
      if( k > 1 )
        G = (G %*% W[[k]]) * D[[k-1]]
      VW[[k]] = mu * VW[[k]] - lr * gW
      Vb[[k]] = mu * Vb[[k]] - lr * gb
      W[[k]] = W[[k]] + VW[[k]]
      b[[k]] = b[[k]] + Vb[[k]]
    }
  }
  step = step * decay
}

# layer outputs of the full data, mapped back to the original row order
A = forward(X, W, b)[[1]]
unshuffle = function(M) { R = M; R[perm,] = M; R }

writeOut = function(M, name)
  writeMM(as(M, "CsparseMatrix"), paste(outDir, name, sep=""))
for( k in 1:K ) {
  writeOut(W[[k]], paste("W", k, sep=""))
  writeOut(b[[k]], paste("b", k, sep=""))
}
writeOut(unshuffle(A[[L+1]]), "HIDDEN")
writeOut(unshuffle(A[[2]]), "H1")
writeOut(matrix(0.5 * sum((A[[K+1]] - X)^2)), "loss")
