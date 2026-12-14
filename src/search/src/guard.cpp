// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// guard.cpp: handling of faults, outside signals and the memory limit.
// A fault inside a chunk of parallel() drops that chunk; the run goes on but exits with EXIT_FAILED. Any other fault
// ends it. The run also fails on a signal that asks it to end, and when its memory is full; the status file
// says so.

#include "common.h"
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>

thread_local GuardJump* t_guard_jump = nullptr;  // where a fault in this thread resumes; null: none
thread_local int* t_held = nullptr;
static std::atomic<int> g_faults{0};  // faults caught so far
extern size_t g_watch;  // bytes of memory at which guard_memory() applies

// Handler for faults. Where the thread has a resume point, the signal is not SIGABRT and fewer than MAXFAULTS faults
// have occurred, it notes the failure and jumps back so that the chunk is dropped; otherwise the run ends here.
static void on_fault(int sig) {
  if (t_guard_jump && sig != SIGABRT && g_faults.fetch_add(1) < MAXFAULTS) {
    fail_note("fault", "% faults; the chain or the batch of pairs at hand was dropped");
    siglongjmp(t_guard_jump->jb, 1);
  }
  run_fail("fault", "the run was ended by a fault");
}

static void on_stop(int) { run_fail("signal", "the run was ended from outside"); }

static const double BURSTS = .96;  // share of mem_real() at which the run fails

// The memory is full.
void guard_memory() {
  run_fail("memory", "the run needs more memory than it may hold: use smaller blocks");
}

// Gives the calling thread a separate signal stack, so that the handlers also run after a stack overflow. The first
// caller gets a static buffer, later ones fresh memory.
void guard_thread() {
  const size_t SZ = 1 << 16;
  static char first[SZ];
  static std::atomic<int> seen{0};
  void* m = seen++ ? mem_space(SZ) : first;
  stack_t s;
  s.ss_sp = m;
  s.ss_size = SZ;
  s.ss_flags = 0;
  sigaltstack(&s, nullptr);
}

// Sets the watched memory level and installs the handlers for faults and for signals that end the run.
void guard_init() {
  g_watch = BURSTS * mem_real();
  guard_thread();
  struct sigaction a, was;
  memset(&a, 0, sizeof a);
  a.sa_handler = on_fault;
  // SA_NODEFER: on_fault leaves by siglongjmp, so the signal must not stay blocked for the next fault.
  a.sa_flags = SA_ONSTACK | SA_NODEFER;
  for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigaction(s, &a, nullptr);
  a.sa_handler = on_stop;
  a.sa_flags = SA_ONSTACK;
  // A signal that the caller has set to be ignored (as nohup does) stays ignored.
  for (int s : {SIGTERM, SIGINT, SIGHUP})
    if (!sigaction(s, nullptr, &was) && was.sa_handler != SIG_IGN) sigaction(s, &a, nullptr);
}
