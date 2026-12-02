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

/**
 * A lazy [Sequence] that evaluates its upstream [source] at most once and caches the resulting
 * elements.
 *
 * The upstream [source] is not iterated until [iterator] is first called. Upon materialization, the
 * reference to [source] is released so upstream pipeline stages and intermediate caches become
 * eligible for garbage collection. Subsequent iterations replay the cached elements without
 * re-executing upstream transformations (such as DP noise addition, contribution sampling, or
 * partition selection).
 *
 * Thread-safe: concurrent calls to [iterator] synchronize on initial materialization so [source] is
 * evaluated at most once; subsequent reads are lock-free.
 */
internal class ReiterableLazySequence<T>(source: Sequence<T>) : Sequence<T> {
  // Kotlin's default Lazy (LazyThreadSafetyMode.SYNCHRONIZED) uses double-checked locking and
  // clears its initializer reference upon completion, releasing `source` for garbage collection.
  private val cached: List<T> by lazy { source.toList() }

  override fun iterator(): Iterator<T> = cached.iterator()
}

internal fun <T> Sequence<T>.asReiterableLazy(): Sequence<T> =
  if (this is ReiterableLazySequence<T>) this else ReiterableLazySequence(this)
