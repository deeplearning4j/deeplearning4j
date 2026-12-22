/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//================== GENERATED CODE - DO NOT MODIFY THIS FILE ==================

package org.nd4j.linalg.factory.ops;

import static org.nd4j.linalg.factory.NDValidation.isSameType;

import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.api.ops.random.custom.RandomBernoulli;
import org.nd4j.linalg.api.ops.random.custom.RandomExponential;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistribution;
import org.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.NDValidation;
import org.nd4j.linalg.factory.Nd4j;

public class NDRandom {
  public NDRandom() {
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Bernoulli distribution,
   * with the specified probability. Array values will have value 1 with probability P and value 0 with probability
   * 1-P.
   *
   * @param p Probability of value 1
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray bernoulli(double p, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new BernoulliDistribution(p, datatype, shape));
  }

  /**
   * Generate a new random variable, where values are randomly sampled according to a Bernoulli
   * distribution, with the specified probability. The shape is a dynamic SDVariable input,
   * unlike bernoulli(), whose shape is a static long... Arg.
   *
   * @param shape Shape of the new random variable, as a rank-1 tensor (INT type)
   * @param p Probability of value 1
   * @return output Tensor with the given shape where values are randomly sampled according to a Bernoulli distribution (NUMERIC type)
   */
  public INDArray bernoulliShapeInput(INDArray shape, double p) {
    NDValidation.validateInteger("bernoulliShapeInput", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new RandomBernoulli(shape, p));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Binomial distribution,
   * with the specified number of trials and probability.
   *
   * @param nTrials Number of trials parameter for the binomial distribution
   * @param p Probability of success for each trial
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray binomial(int nTrials, double p, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new BinomialDistribution(nTrials, p, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a exponential distribution:
   * P(x) = lambda * exp(-lambda * x)
   *
   * Inputs must satisfy the following constraints: <br>
   * Must be positive: {@code lambda > 0}<br>
   *
   * @param lambda lambda parameter
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray exponential(double lambda, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    Preconditions.checkArgument(lambda > 0, "Must be positive");
    INDArray[] __tmp = Nd4j.exec(new RandomExponential(lambda, datatype, shape));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Gamma distribution
   * with shape alpha and rate beta (mean alpha / beta, variance alpha / beta^2)
   *
   * @param alpha Shape parameter alpha ({@code alpha <= 0} or NaN gives 0)
   * @param beta Rate parameter beta ({@code beta <= 0} or NaN gives NaN)
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray gamma(double alpha, double beta, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new GammaDistribution(alpha, beta, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Log Normal distribution,
   * i.e., {@code log(x) ~ N(mean, stdev)}
   *
   * @param mean Mean value for the random array
   * @param stddev Standard deviation for the random array
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray logNormal(double mean, double stddev, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new LogNormalDistribution(mean, stddev, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Gaussian (normal) distribution,
   * N(mean, stdev)<br>
   *
   * @param mean Mean value for the random array
   * @param stddev Standard deviation for the random array
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray normal(double mean, double stddev, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new GaussianDistribution(mean, stddev, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Gaussian (normal) distribution,
   * N(mean, stdev). However, any values more than 1 standard deviation from the mean are dropped and re-sampled
   *
   * @param mean Mean value for the random array
   * @param stddev Standard deviation for the random array
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray normalTruncated(double mean, double stddev, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new TruncatedNormalDistribution(mean, stddev, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a Poisson distribution
   * with rate lambda. Values are whole numbers stored in the requested data type.
   *
   * @param lambda Rate (mean) parameter lambda ({@code lambda <= 0} or NaN gives 0)
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray poisson(double lambda, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new PoissonDistribution(lambda, datatype, shape));
  }

  /**
   * Generate a new random INDArray, where values are randomly sampled according to a uniform distribution,
   * U(min,max)
   *
   * @param min Minimum value
   * @param max Maximum value.
   * @param datatype Data type of the output variable
   * @param shape Shape of the new random INDArray, as a 1D array (Size: AtLeast(min=0))
   * @return output Tensor with the given shape where values are randomly sampled according to a %OP_NAME% distribution (NUMERIC type)
   */
  public INDArray uniform(double min, double max, DataType datatype, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    return Nd4j.exec(new UniformDistribution(min, max, datatype, shape));
  }

  /**
   * Generate a new random variable, where values are randomly sampled according to a uniform
   * distribution U(min,max). The shape is a dynamic SDVariable input, unlike uniform(), whose
   * shape is a static long... Arg.
   *
   * @param shape Shape of the new random variable, as a rank-1 tensor (INT type)
   * @param min Minimum value
   * @param max Maximum value
   * @return output Tensor with the given shape where values are randomly sampled according to a uniform distribution (NUMERIC type)
   */
  public INDArray uniformShapeInput(INDArray shape, double min, double max) {
    NDValidation.validateInteger("uniformShapeInput", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new DistributionUniform(shape, min, max));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }
}
