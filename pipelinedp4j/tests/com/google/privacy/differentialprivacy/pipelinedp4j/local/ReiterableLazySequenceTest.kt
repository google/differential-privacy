/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.privacy.differentialprivacy.pipelinedp4j.local

import com.google.common.truth.Truth.assertThat
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.assertFailsWith
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class ReiterableLazySequenceTest {

  @Test
  fun doesNotEvaluateUpstreamUntilIterated() {
    var evaluated = false
    val lazySeq =
      ReiterableLazySequence(
        sequence {
          evaluated = true
          yield(1)
        }
      )

    assertThat(evaluated).isFalse()

    assertThat(lazySeq.toList()).containsExactly(1)
    assertThat(evaluated).isTrue()
  }

  @Test
  fun evaluatesUpstreamOnlyOnceAcrossMultipleIterations() {
    val evaluationCount = AtomicInteger(0)
    val lazySeq =
      ReiterableLazySequence(
        sequence {
          val run = evaluationCount.incrementAndGet()
          yield(run * 10 + 1)
          yield(run * 10 + 2)
        }
      )

    assertThat(lazySeq.first()).isEqualTo(11)
    assertThat(lazySeq.toList()).containsExactly(11, 12).inOrder()
    assertThat(lazySeq.toList()).containsExactly(11, 12).inOrder()
    assertThat(evaluationCount.get()).isEqualTo(1)
  }

  @Test
  fun nestedIteration_evaluatesUpstreamOnceAndYieldsAllPairs() {
    val evaluationCount = AtomicInteger(0)
    val lazySeq =
      ReiterableLazySequence(
        sequence {
          evaluationCount.incrementAndGet()
          yield("a")
          yield("b")
        }
      )

    val pairs = buildList {
      for (first in lazySeq) {
        for (second in lazySeq) {
          add(first to second)
        }
      }
    }

    assertThat(pairs).containsExactly("a" to "a", "a" to "b", "b" to "a", "b" to "b").inOrder()
    assertThat(evaluationCount.get()).isEqualTo(1)
  }

  @Test
  fun emptySequence_isReiterableAndEvaluatedOnce() {
    val evaluationCount = AtomicInteger(0)
    val lazySeq = ReiterableLazySequence<Int>(sequence { evaluationCount.incrementAndGet() })

    assertThat(lazySeq.toList()).isEmpty()
    assertThat(lazySeq.toList()).isEmpty()
    assertThat(evaluationCount.get()).isEqualTo(1)
  }

  @Test
  fun oneShotSourceSequence_canBeIteratedMultipleTimes() {
    val oneShot = sequenceOf(1, 2, 3).constrainOnce()
    val lazySeq = ReiterableLazySequence(oneShot)

    assertThat(lazySeq.toList()).containsExactly(1, 2, 3).inOrder()
    assertThat(lazySeq.toList()).containsExactly(1, 2, 3).inOrder()
  }

  @Test
  fun asReiterableLazy_isIdempotent() {
    val first = sequenceOf(1, 2).asReiterableLazy()
    val second = first.asReiterableLazy()

    assertThat(second).isSameInstanceAs(first)
  }

  @Test
  fun exceptionDuringEvaluation_propagatesAndAllowsRetryOnceReady() {
    var ready = false
    val lazySeq =
      ReiterableLazySequence(
        sequence {
          check(ready) { "Not ready yet" }
          yield(42)
        }
      )

    val exception = assertFailsWith<IllegalStateException> { lazySeq.toList() }
    assertThat(exception).hasMessageThat().contains("Not ready yet")

    ready = true
    assertThat(lazySeq.toList()).containsExactly(42)
    assertThat(lazySeq.toList()).containsExactly(42)
  }

  @Test
  fun concurrentIterations_evaluateUpstreamOnlyOnce() {
    val numThreads = 8
    val evaluationCount = AtomicInteger(0)
    val lazySeq =
      ReiterableLazySequence(
        sequence {
          val run = evaluationCount.incrementAndGet()
          Thread.yield()
          yield(run)
          yield(run + 1)
        }
      )
    val startLatch = CountDownLatch(1)
    val readyLatch = CountDownLatch(numThreads)
    val executor = Executors.newFixedThreadPool(numThreads)
    try {
      val futures: List<Future<List<Int>>> =
        List(numThreads) {
          executor.submit<List<Int>> {
            readyLatch.countDown()
            assertThat(startLatch.await(10, TimeUnit.SECONDS)).isTrue()
            lazySeq.toList()
          }
        }
      assertThat(readyLatch.await(10, TimeUnit.SECONDS)).isTrue()
      startLatch.countDown()

      for (future in futures) {
        assertThat(future.get(10, TimeUnit.SECONDS)).containsExactly(1, 2).inOrder()
      }
      assertThat(evaluationCount.get()).isEqualTo(1)
    } finally {
      executor.shutdownNow()
    }
  }
}
