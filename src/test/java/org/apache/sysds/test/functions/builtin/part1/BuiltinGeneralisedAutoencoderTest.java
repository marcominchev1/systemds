/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

package org.apache.sysds.test.functions.builtin.part1;

import org.apache.sysds.runtime.matrix.data.MatrixValue;
import org.apache.sysds.test.AutomatedTestBase;
import org.apache.sysds.test.TestUtils;
import org.junit.Assert;
import org.junit.Test;

import java.util.HashMap;

public class BuiltinGeneralisedAutoencoderTest extends AutomatedTestBase {
	private final static String TEST_NAME = "autoencoder";
	private final static String TEST_DIR = "functions/builtin/";
	private static final String TEST_CLASS_DIR = TEST_DIR + BuiltinGeneralisedAutoencoderTest.class.getSimpleName() + "/";

	private final static int rows = 300;
	private final static int cols = 20;
	private final static double sparsity = 0.7;
	private final static int epochs = 5;
	private final static int batch = 64;
	private final static double step = 0.1;
	private final static double tolerance = 2e-3;
	// relative tolerance on the final loss of multi-worker training vs. the sequential R reference
	private final static double lossTolerance = 0.05;

	@Override
	public void setUp() {
		TestUtils.clearAssertionInformation();
		addTestConfiguration(TEST_CLASS_DIR, TEST_NAME);
	}

	@Test
	public void testTwoLayersTanh() {
		runAutoencoderTest(new int[] {12, 4}, "tanh", false, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testThreeLayersTanh() {
		runAutoencoderTest(new int[] {16, 8, 3}, "tanh", false, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testFiveLayersTanh() {
		runAutoencoderTest(new int[] {18, 14, 10, 6, 3}, "tanh", false, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testThreeLayersSigmoid() {
		runAutoencoderTest(new int[] {16, 8, 3}, "sigmoid", false, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testFourLayersRelu() {
		runAutoencoderTest(new int[] {16, 12, 8, 4}, "relu", false, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testParamservBSPOneWorker() {
		runAutoencoderTest(new int[] {16, 8, 3}, "tanh", true, 1, "BSP", 0.9, 0.95);
	}

	@Test
	public void testParamservASPOneWorker() {
		runAutoencoderTest(new int[] {16, 8, 3}, "tanh", true, 1, "ASP", 0.9, 0.95);
	}

	// 150 rows per worker and batches of 64, 64 and 22 rows
	@Test
	public void testParamservBSPTwoWorkers() {
		runAutoencoderTest(new int[] {16, 8, 3}, "tanh", true, 2, "BSP", 0.9, 0.5);
	}

	// 100 rows per worker and batches of 64 and 36 rows; without momentum, because stale
	// asynchronous gradients combined with momentum 0.9 make the training diverge
	@Test
	public void testParamservASPThreeWorkers() {
		runAutoencoderTest(new int[] {16, 8, 3}, "tanh", true, 3, "ASP", 0, 0.5);
	}

	private void runAutoencoderTest(int[] hidden, String act, boolean usePs, int workers, String utype,
		double mu, double decay) {
		loadTestConfiguration(getTestConfiguration(TEST_NAME));
		int K = 2 * hidden.length;

		String HOME = SCRIPT_DIR + TEST_DIR;
		fullDMLScriptName = HOME + TEST_NAME + ".dml";
		programArgs = new String[] {"-nvargs", "X=" + input("X"), "hidden=" + input("hidden"),
			"W_rand=" + input("W_rand"), "order_rand=" + input("order_rand"), "act=" + act, "out_act=none",
			"epochs=" + epochs, "batch=" + batch, "step=" + step, "decay=" + decay, "mu=" + mu,
			"W=" + output("W"), "b=" + output("b"), "HIDDEN=" + output("HIDDEN"), "H1=" + output("H1"),
			"loss=" + output("loss"), "use_ps=" + String.valueOf(usePs).toUpperCase(), "workers=" + workers,
			"utype=" + utype};
		fullRScriptName = HOME + TEST_NAME + ".R";
		rCmd = getRCmd(inputDir(), act, "none", String.valueOf(epochs), String.valueOf(batch),
			String.valueOf(step), String.valueOf(decay), String.valueOf(mu), expectedDir());

		writeInputMatrixWithMTD("X", getRandomMatrix(rows, cols, 0, 1, sparsity, 27), true);
		double[][] h = new double[hidden.length][1];
		for(int i = 0; i < hidden.length; i++)
			h[i][0] = hidden[i];
		writeInputMatrixWithMTD("hidden", h, true);

		// layer sizes m, h1, ..., hL, ..., h1, m; the k-th initial matrix has shape size(k) x size(k-1)
		// and all of them are stacked by rows into one W_rand input, zero-padded to cols columns
		int[] sizes = new int[K + 1];
		sizes[0] = sizes[K] = cols;
		for(int i = 0; i < hidden.length; i++)
			sizes[i + 1] = sizes[K - 1 - i] = hidden[i];
		int totalRows = 0;
		for(int k = 1; k <= K; k++)
			totalRows += sizes[k];
		double[][] W_rand = new double[totalRows][cols];
		int beg = 0;
		for(int k = 1; k <= K; k++) {
			double[][] Wk = getRandomMatrix(sizes[k], sizes[k - 1], -1, 1, 1, 800 + k);
			for(int i = 0; i < sizes[k]; i++)
				System.arraycopy(Wk[i], 0, W_rand[beg + i], 0, sizes[k - 1]);
			beg += sizes[k];
		}
		writeInputMatrixWithMTD("W_rand", W_rand, true);
		writeInputMatrixWithMTD("order_rand", getRandomMatrix(rows, 1, 0, 1, 1, 143), true);

		runTest(true, false, null, -1);
		runRScript(true);

		HashMap<MatrixValue.CellIndex, Double> loss = readDMLMatrixFromOutputDir("loss");
		double loss0 = loss.get(new MatrixValue.CellIndex(1, 1));
		double loss1 = loss.get(new MatrixValue.CellIndex(2, 1));
		Assert.assertTrue("loss did not decrease: " + loss0 + " -> " + loss1, loss1 < loss0);

		if(!usePs || workers == 1) {
			// one worker sees the same batches in the same order as the sequential algorithm
			for(int k = 1; k <= K; k++) {
				compare("W" + k);
				compare("b" + k);
			}
			compare("HIDDEN");
			compare("H1");
		}
		else {
			double lossR = readRMatrixFromExpectedDir("loss").get(new MatrixValue.CellIndex(1, 1));
			Assert.assertEquals("final loss of paramserv vs. sequential R", 1, loss1 / lossR, lossTolerance);
		}
	}

	private void compare(String name) {
		HashMap<MatrixValue.CellIndex, Double> dml = readDMLMatrixFromOutputDir(name);
		HashMap<MatrixValue.CellIndex, Double> r = readRMatrixFromExpectedDir(name);
		TestUtils.compareMatrices(dml, r, tolerance, name + "-DML", name + "-R");
	}
}
