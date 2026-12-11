// Copyright 2026 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package mm

import (
	"sort"
	"time"

	"gvisor.dev/gvisor/pkg/abi/linux"
	"gvisor.dev/gvisor/pkg/atomicbitops"
	"gvisor.dev/gvisor/pkg/context"
	"gvisor.dev/gvisor/pkg/hostarch"
	"gvisor.dev/gvisor/pkg/safemem"
	"gvisor.dev/gvisor/pkg/sentry/memmap"
	"gvisor.dev/gvisor/pkg/sync"
)

// Retained mappings.
//
// An application that maps, fills and unmaps anonymous memory in a loop (as
// musl's allocator does for every larger buffer) pays, per round, for one
// mmap and one munmap executed in the platform's address space, one host page
// fault per page, and the release of the pages to the host. When enabled,
// munmap of a whole private anonymous read/write mapping instead moves the
// mapping into a small per-MemoryManager cache: the vma and pmas are removed
// (so the sentry treats the range as unmapped), but the pages stay allocated
// and stay mapped in the platform AddressSpace. The next anonymous mmap of
// the same length gets the same address range and the same pages back,
// zeroed by the sentry, without any platform call.
//
// Retention is bounded in what it costs: reuse zeroes the pages that are
// committed and leaves the others uncommitted, an entry that is not reused
// within retainMaxAgeTicks is released, and the pages of reused mappings are
// kept only up to a bound (see "Kept pages" below).
//
// This deviates from Linux in one way: between munmap and reuse or eviction,
// the application can still read and write the range without a fault. The
// sentry itself (copyin/copyout) fails with EFAULT, since the vma is gone.
//
// Invariants:
//
//   - The search for the address of a new mapping keeps clear of retained
//     entries while there is room elsewhere (lowestFree, highestFree).
//
//   - No vma overlaps a retained entry. Every site that inserts a vma first
//     calls evictRetainedLocked for the new range, which unmaps overlapping
//     entries from the AddressSpace and releases their pages; otherwise the
//     application could reach the old pages through a new mapping.
//
//   - An entry's AddressSpace mapping may have been removed behind its back
//     (by an unmapASLocked call over a wider range). That is harmless: after
//     reuse the first access faults into the sentry, which finds the pma and
//     maps it again.
//
//   - Entries never leave their MemoryManager: a forked child starts with an
//     empty cache and a new AddressSpace.
//
//   - A MemoryManager whose cache is not empty is in retainAger.mms, so that
//     its entries age also when it makes no further calls.
//
// Lock order: MemoryManager.mappingMu, then retainAger.mu.

// retainLimitBytes is the maximum number of bytes each MemoryManager may
// retain. 0 disables retained mappings. It is set once at boot.
var retainLimitBytes uint64

// retainSandboxFactor bounds the memory retained by all MemoryManagers
// together to this many times retainLimitBytes, so that a sandbox with many
// processes cannot retain an unbounded amount.
const retainSandboxFactor = 4

// retainSandboxBytes is the number of bytes retained by all MemoryManagers.
var retainSandboxBytes atomicbitops.Uint64

// Kept pages.
//
// A mapping that comes out of the cache keeps the pages that were committed
// when it was unmapped; that is what makes reuse fast. A program that fills
// a buffer, unmaps it, maps the same length again and then uses little of it
// would so hold memory it no longer uses, for as long as the new mapping
// lives. This is bounded like the cache itself: the bytes in live mappings
// that came out of the cache with their pages kept (pma.kept) are counted
// per MemoryManager (retainKeptBytes) and per sandbox (retainSandboxKeptBytes),
// and a reuse that would take either count over its bound (retainLimitBytes,
// retainSandboxFactor times that) decommits the entry and hands it out empty,
// which costs a host page fault per page touched afterwards.
//
// The count is of mapping lengths, and it errs to the high side only:
//   - a piece counts in full also when only part of its pages were committed;
//   - after fork the pages count in the parent and in the child;
//   - part of a huge page that is decommitted in place (MADV_DONTNEED) stays
//     counted until it is unmapped.
// A pma leaves the count when it is removed for any reason (munmap of all or
// part of it, MADV_DONTNEED, retention, teardown); mremap moves it and
// mprotect splits it without changing the count.

// retainSandboxKeptBytes is the sum of retainKeptBytes of all MemoryManagers.
var retainSandboxKeptBytes atomicbitops.Uint64

// keepLocked adds length bytes to the kept count.
//
// +checklocks:mm.activeMu
func (mm *MemoryManager) keepLocked(length uint64) {
	mm.retainKeptBytes += length
	retainSandboxKeptBytes.Add(length)
}

// unkeepPMALocked takes the pma at pseg, which is about to be removed, out of
// the kept count.
//
// +checklocks:mm.activeMu
func (mm *MemoryManager) unkeepPMALocked(pseg pmaIterator) {
	if pma := pseg.ValuePtr(); pma.kept {
		pma.kept = false
		length := uint64(pseg.Range().Length())
		mm.retainKeptBytes -= length
		retainSandboxKeptBytes.Add(^(length - 1)) // subtract length
	}
}

// forgetKeptLocked zeroes mm's kept count; mm's pmas are all gone or about
// to go.
//
// +checklocks:mm.activeMu
func (mm *MemoryManager) forgetKeptLocked() {
	if n := mm.retainKeptBytes; n != 0 {
		mm.retainKeptBytes = 0
		retainSandboxKeptBytes.Add(^(n - 1)) // subtract n
	}
}

// retainMaxEntryBytes is the largest mapping that is retained.
const retainMaxEntryBytes = 4 << 20

// retainMaxEntries is the largest number of entries per MemoryManager. Each
// entry can be a mapping of its own in the AddressSpace, and one munmap or
// fixed mmap over a region releases every entry in it under mappingMu.
const retainMaxEntries = 4096

// Retained entries age in ticks of retainTickPeriod. An entry that has seen
// retainMaxAgeTicks ticks without being reused is released, so it lives
// between retainMaxAgeTicks-1 and retainMaxAgeTicks periods. An allocator
// that maps and unmaps in a loop reuses an entry within microseconds; what is
// still unused after a second is memory an idle process would otherwise keep
// from the rest of the sandbox.
const (
	retainTickPeriod  = time.Second
	retainMaxAgeTicks = 2
)

// retainTick counts the ticks since boot.
var retainTick atomicbitops.Uint32

// retainAger holds the MemoryManagers whose retained entries must age.
var retainAger struct {
	mu sync.Mutex
	// +checklocks:mu
	mms map[*MemoryManager]struct{}
}

// SetRetainUnmapped sets the per-MemoryManager limit, in MiB, for unmapped
// anonymous memory that is kept mapped for reuse. It must be called before
// any MemoryManager is used, and at most once with a value other than 0.
func SetRetainUnmapped(mib uint) {
	retainLimitBytes = uint64(mib) << 20
	if retainLimitBytes != 0 {
		go func() {
			for range time.Tick(retainTickPeriod) {
				retainAgeAll()
			}
		}()
	}
}

// retainAgeAll advances the tick and releases the entries that have become
// too old in every MemoryManager.
func retainAgeAll() {
	now := retainTick.Add(1)
	retainAger.mu.Lock()
	mms := make([]*MemoryManager, 0, len(retainAger.mms))
	for mm := range retainAger.mms {
		mms = append(mms, mm)
	}
	retainAger.mu.Unlock()
	for _, mm := range mms {
		mm.mappingMu.Lock()
		mm.evictAgedRetainedLocked(now)
		mm.mappingMu.Unlock()
	}
}

// retainedPiece is one former pma of a retained mapping.
type retainedPiece struct {
	ar   hostarch.AddrRange
	off  uint64
	huge bool

	// allCommitted is pma.allCommitted of the former pma.
	allCommitted bool
}

func (p *retainedPiece) fileRange() memmap.FileRange {
	return memmap.FileRange{Start: p.off, End: p.off + uint64(p.ar.Length())}
}

// retainedEntry is an unmapped anonymous mapping whose pages are still
// allocated and (normally) still mapped in the AddressSpace.
type retainedEntry struct {
	ar hostarch.AddrRange

	// pieces cover ar completely, in address order.
	pieces []retainedPiece

	// older and newer link entries in order of retention.
	older, newer *retainedEntry

	// tick is the value of retainTick when the entry was retained.
	tick uint32
}

// retainStats counts retained-mapping events.
type retainStats struct {
	munmapRetained uint64 // munmaps that took the fast path
	mmapReused     uint64 // mmaps served from the cache

	// munmap misses.
	missTooBig     uint64 // longer than retainMaxEntryBytes or the limit
	missNotOneVMA  uint64 // range not inside one vma
	missVMAKind    uint64 // vma is not a plain anonymous private RW mapping
	missNoAS       uint64 // no AddressSpace, pinned pages, or fork in progress
	missPMAPartial uint64 // pmas do not cover the range
	missPMAKind    uint64 // a pma is copy-on-write or otherwise not plain
	missSandbox    uint64 // the sandbox-wide limit is reached

	// mmap misses (eligible mmaps only).
	missNoEntry     uint64 // no entry of that length
	missReuseFailed uint64 // entry found but could not be used

	evictCapacity uint64 // evicted to make room
	evictOverlap  uint64 // evicted because a vma was created or removed there
	evictAll      uint64 // evicted at teardown or before save
	evictAge      uint64 // evicted because not reused in time

	reuseDecommitted uint64 // reuses handed out empty: kept bytes at their bound
}

// retainCache holds a MemoryManager's retained mappings. It is protected by
// MemoryManager.mappingMu (held for writing).
type retainCache struct {
	// byAddr holds all entries sorted by address. Entries do not overlap.
	byAddr []*retainedEntry

	// byLen holds all entries by length; the most recently retained entry
	// of a length is last.
	byLen map[uint64][]*retainedEntry

	// oldest and newest are the ends of the retention-order list.
	oldest, newest *retainedEntry

	// bytes is the total length of all entries.
	bytes uint64

	// registered is true if the MemoryManager is in retainAger.mms.
	registered bool

	stats retainStats
}

// addrIndex returns the index in c.byAddr of the first entry that ends after
// addr.
func (c *retainCache) addrIndex(addr hostarch.Addr) int {
	return sort.Search(len(c.byAddr), func(i int) bool {
		return c.byAddr[i].ar.End > addr
	})
}

// lowestFree returns the lowest part of gr that is at least length bytes long
// and holds no retained entry, and false if there is none. With an empty
// cache, or none, that is gr itself, if it is long enough.
//
// The search for an address for a new mapping uses this to keep clear of
// retained mappings, which a new mapping over them would release: an
// application that maps several lengths in turn would otherwise lose the
// entries of one length to the mappings of another.
func (c *retainCache) lowestFree(gr hostarch.AddrRange, length uint64) (hostarch.AddrRange, bool) {
	if c == nil || len(c.byAddr) == 0 {
		return gr, uint64(gr.Length()) >= length
	}
	start := gr.Start
	for i := c.addrIndex(start); start < gr.End; i++ {
		end := gr.End
		if i < len(c.byAddr) && c.byAddr[i].ar.Start < end {
			end = c.byAddr[i].ar.Start
		}
		if end > start && uint64(end-start) >= length {
			return hostarch.AddrRange{Start: start, End: end}, true
		}
		if i == len(c.byAddr) {
			break
		}
		start = c.byAddr[i].ar.End
	}
	return hostarch.AddrRange{}, false
}

// highestFree is lowestFree for a search from the top.
func (c *retainCache) highestFree(gr hostarch.AddrRange, length uint64) (hostarch.AddrRange, bool) {
	if c == nil || len(c.byAddr) == 0 {
		return gr, uint64(gr.Length()) >= length
	}
	end := gr.End
	// i is the last entry that starts below end.
	i := sort.Search(len(c.byAddr), func(i int) bool {
		return c.byAddr[i].ar.Start >= end
	}) - 1
	for ; end > gr.Start; i-- {
		start := gr.Start
		if i >= 0 && c.byAddr[i].ar.End > start {
			start = c.byAddr[i].ar.End
		}
		if end > start && uint64(end-start) >= length {
			return hostarch.AddrRange{Start: start, End: end}, true
		}
		if i < 0 {
			break
		}
		end = c.byAddr[i].ar.Start
	}
	return hostarch.AddrRange{}, false
}

func (c *retainCache) insert(e *retainedEntry) {
	i := c.addrIndex(e.ar.Start)
	c.byAddr = append(c.byAddr, nil)
	copy(c.byAddr[i+1:], c.byAddr[i:])
	c.byAddr[i] = e

	if c.byLen == nil {
		c.byLen = make(map[uint64][]*retainedEntry)
	}
	l := uint64(e.ar.Length())
	c.byLen[l] = append(c.byLen[l], e)

	e.older = c.newest
	e.newer = nil
	if c.newest != nil {
		c.newest.newer = e
	} else {
		c.oldest = e
	}
	c.newest = e
	c.bytes += l
	retainSandboxBytes.Add(l)
}

func (c *retainCache) remove(e *retainedEntry) {
	i := c.addrIndex(e.ar.Start)
	// c.byAddr[i] == e, since entries do not overlap.
	copy(c.byAddr[i:], c.byAddr[i+1:])
	c.byAddr[len(c.byAddr)-1] = nil
	c.byAddr = c.byAddr[:len(c.byAddr)-1]

	l := uint64(e.ar.Length())
	s := c.byLen[l]
	for j := len(s) - 1; j >= 0; j-- {
		if s[j] == e {
			copy(s[j:], s[j+1:])
			s[len(s)-1] = nil
			s = s[:len(s)-1]
			break
		}
	}
	if len(s) == 0 {
		delete(c.byLen, l)
	} else {
		c.byLen[l] = s
	}

	if e.older != nil {
		e.older.newer = e.newer
	} else {
		c.oldest = e.newer
	}
	if e.newer != nil {
		e.newer.older = e.older
	} else {
		c.newest = e.older
	}
	e.older, e.newer = nil, nil
	c.bytes -= l
	retainSandboxBytes.Add(^(l - 1)) // subtract l
}

// isRetainableVMA returns true if v is a plain anonymous private read/write
// mapping, as created by retainableMMapOpts.
func isRetainableVMA(v *vma) bool {
	return v.mappable == nil &&
		v.id == nil &&
		v.realPerms == hostarch.ReadWrite &&
		v.effectivePerms == hostarch.ReadWrite &&
		v.maxPerms == hostarch.AnyAccess &&
		v.private &&
		!v.growsDown &&
		!v.isStack &&
		!v.dontfork &&
		!v.eagerForkCopy &&
		!v.sealed &&
		v.mlockMode == memmap.MLockNone &&
		v.numaPolicy == linux.MPOL_DEFAULT &&
		v.numaNodemask == 0 &&
		v.name == "" &&
		v.nameMut == memmap.NameMutAnon
}

// retainableMMapOpts returns true if opts asks for a mapping that a retained
// entry can serve: exactly the mappings for which isRetainableVMA holds,
// placed wherever the sentry likes.
func retainableMMapOpts(opts *memmap.MMapOpts) bool {
	return opts.Mappable == nil &&
		opts.MappingIdentity == nil &&
		opts.Addr == 0 &&
		!opts.Fixed &&
		!opts.Map32Bit &&
		opts.Perms == hostarch.ReadWrite &&
		opts.MaxPerms == hostarch.AnyAccess &&
		opts.Private &&
		!opts.GrowsDown &&
		!opts.Stack &&
		opts.PlatformEffect == memmap.PlatformEffectDefault &&
		opts.MLockMode == memmap.MLockNone &&
		opts.Name == "" &&
		opts.NameMut == memmap.NameMutAnon &&
		!opts.Force &&
		!opts.EagerForkCopy &&
		!opts.Sealed
}

// retainUnmappedLocked tries to move the mapping at ar into the retained
// cache instead of unmapping it. It returns true if it did, in which case ar
// has no vma or pmas anymore.
//
// Preconditions:
//   - retainLimitBytes != 0.
//   - ar.Length() != 0.
//   - ar must be page-aligned.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) retainUnmappedLocked(ctx context.Context, ar hostarch.AddrRange) bool {
	c := &mm.retained
	length := uint64(ar.Length())
	if length > retainMaxEntryBytes || length > retainLimitBytes {
		c.stats.missTooBig++
		return false
	}
	if retainSandboxBytes.Load()+length > retainSandboxFactor*retainLimitBytes && c.bytes < length {
		// Other MemoryManagers hold the sandbox's allowance, and this
		// one cannot make room by evicting its own entries.
		c.stats.missSandbox++
		return false
	}
	vseg := mm.vmas.FindSegment(ar.Start)
	if !vseg.Ok() || vseg.End() < ar.End {
		c.stats.missNotOneVMA++
		return false
	}
	vma := vseg.ValuePtr()
	if !isRetainableVMA(vma) {
		c.stats.missVMAKind++
		return false
	}

	mm.activeMu.Lock()
	if mm.as == nil || mm.hasPinned || mm.captureInvalidations {
		mm.activeMu.Unlock()
		c.stats.missNoAS++
		return false
	}
	// Check that plain private pmas cover all of ar before changing anything.
	npieces := 0
	addr := ar.Start
	for pseg := mm.pmas.FindSegment(ar.Start); ; pseg = pseg.NextSegment() {
		if !pseg.Ok() || pseg.Start() > addr {
			mm.activeMu.Unlock()
			c.stats.missPMAPartial++
			return false
		}
		pma := pseg.ValuePtr()
		if !pma.private || pma.needCOW || pma.file != mm.mf ||
			pma.translatePerms != hostarch.AnyAccess ||
			pma.effectivePerms != vma.effectivePerms ||
			pma.maxPerms != vma.maxPerms {
			mm.activeMu.Unlock()
			c.stats.missPMAKind++
			return false
		}
		npieces++
		addr = pseg.End()
		if addr >= ar.End {
			break
		}
	}

	// Take the pmas out without unmapping them from mm.as and without
	// dropping their reference on the file range, which the entry inherits.
	e := &retainedEntry{
		ar:     ar,
		pieces: make([]retainedPiece, 0, npieces),
		tick:   retainTick.Load(),
	}
	pseg := mm.pmas.FindSegment(ar.Start)
	for pseg.Ok() && pseg.Start() < ar.End {
		pseg = mm.pmas.Isolate(pseg, ar)
		pma := pseg.ValuePtr()
		e.pieces = append(e.pieces, retainedPiece{
			ar:           pseg.Range(),
			off:          pma.off,
			huge:         pma.huge,
			allCommitted: pma.allCommitted,
		})
		mm.removeRSSLocked(pseg.Range())
		mm.unkeepPMALocked(pseg)
		pseg = mm.pmas.Remove(pseg).NextSegment()
	}
	mm.activeMu.Unlock()

	// The vma has no Mappable and no MappingIdentity, so this only removes
	// it and updates the address space accounting.
	mm.removeVMAsLocked(ctx, ar, nil /* droppedIDs */)

	// Make room, oldest first.
	for c.oldest != nil && (c.bytes+length > retainLimitBytes || len(c.byAddr) >= retainMaxEntries || retainSandboxBytes.Load()+length > retainSandboxFactor*retainLimitBytes) {
		old := c.oldest
		c.remove(old)
		mm.releaseRetainedEntryLocked(old)
		c.stats.evictCapacity++
	}
	c.insert(e)
	if !c.registered {
		c.registered = true
		retainAger.mu.Lock()
		if retainAger.mms == nil {
			retainAger.mms = make(map[*MemoryManager]struct{})
		}
		retainAger.mms[mm] = struct{}{}
		retainAger.mu.Unlock()
	}
	c.stats.munmapRetained++
	return true
}

// mmapRetainedLocked tries to serve the anonymous mapping described by opts
// from the retained cache. On success it returns the address of the new
// mapping, whose memory reads as zero.
//
// Preconditions:
//   - retainLimitBytes != 0.
//   - opts must be valid as defined by the checks in MMap, and opts.Length
//     must be page-aligned.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) mmapRetainedLocked(ctx context.Context, opts *memmap.MMapOpts) (hostarch.Addr, bool) {
	if !retainableMMapOpts(opts) {
		return 0, false
	}
	c := &mm.retained
	s := c.byLen[opts.Length]
	if len(s) == 0 {
		c.stats.missNoEntry++
		return 0, false
	}
	// Take the entry out of the cache first: from here on it is either
	// turned back into a mapping or released.
	e := s[len(s)-1]
	c.remove(e)

	// Keep the pages only within the bounds on kept bytes.
	length := uint64(e.ar.Length())
	mm.activeMu.Lock()
	keep := mm.retainKeptBytes+length <= retainLimitBytes &&
		retainSandboxKeptBytes.Load()+length <= retainSandboxFactor*retainLimitBytes
	mm.activeMu.Unlock()
	if !keep {
		c.stats.reuseDecommitted++
	}

	// Make the pages read as zero. Nothing in the sentry refers to them
	// now; the application could only reach them through a pointer it kept
	// after munmap.
	for i := range e.pieces {
		p := &e.pieces[i]
		var err error
		if !keep {
			mm.mf.Decommit(p.fileRange())
			p.allCommitted = false
		} else if p.huge || p.allCommitted {
			// Every page is committed (a huge page is so as a whole by
			// its first touch): zero them where they are.
			var ims safemem.BlockSeq
			ims, err = mm.mf.MapInternal(p.fileRange(), hostarch.ReadWrite)
			if err == nil {
				_, err = safemem.ZeroSeq(ims)
			}
		} else {
			// Zero what the application touched and leave the rest
			// uncommitted, as in a new mapping: a mapping of which
			// little was used must not cost its full length because
			// it came from the cache.
			p.allCommitted, err = mm.mf.ZeroCommitted(p.fileRange())
		}
		if err != nil {
			mm.releaseRetainedEntryLocked(e)
			c.stats.missReuseFailed++
			return 0, false
		}
	}

	// Create the vma through the usual path, at the entry's address, so
	// that limits and accounting apply as for any other mapping.
	fixedOpts := *opts
	fixedOpts.Addr = e.ar.Start
	fixedOpts.Fixed = true
	vseg, ar, _, err := mm.createVMALocked(ctx, fixedOpts, nil /* droppedIDs */)
	if err != nil {
		mm.releaseRetainedEntryLocked(e)
		c.stats.missReuseFailed++
		return 0, false
	}
	vma := vseg.ValuePtr()

	// Put the pmas back. mm.as still maps them (or, if it lost them, the
	// first access faults and maps them again).
	mm.activeMu.Lock()
	pgap := mm.pmas.FindGap(ar.Start)
	for i := range e.pieces {
		p := &e.pieces[i]
		mm.addRSSLocked(p.ar)
		if keep {
			mm.keepLocked(uint64(p.ar.Length()))
		}
		pgap = mm.pmas.Insert(pgap, p.ar, pma{
			file:           mm.mf,
			off:            p.off,
			translatePerms: hostarch.AnyAccess,
			effectivePerms: vma.effectivePerms,
			maxPerms:       vma.maxPerms,
			private:        true,
			huge:           p.huge,
			allCommitted:   p.allCommitted,
			kept:           keep,
		}).NextGap()
	}
	mm.activeMu.Unlock()

	c.stats.mmapReused++
	return ar.Start, true
}

// releaseRetainedEntryLocked unmaps e, which must already be out of the
// cache, from mm.as and releases its pages.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) releaseRetainedEntryLocked(e *retainedEntry) {
	// AddressSpace mappings must be removed before the file range is
	// released.
	mm.activeMu.Lock()
	mm.unmapASLocked(e.ar)
	mm.activeMu.Unlock()
	for i := range e.pieces {
		mm.mf.DecRef(e.pieces[i].fileRange())
	}
	e.pieces = nil
}

// evictRetainedLocked releases all retained entries that overlap ar. It must
// be called before a vma is inserted in ar.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) evictRetainedLocked(ar hostarch.AddrRange) {
	c := &mm.retained
	if len(c.byAddr) == 0 {
		return
	}
	for {
		i := c.addrIndex(ar.Start)
		if i == len(c.byAddr) || c.byAddr[i].ar.Start >= ar.End {
			return
		}
		e := c.byAddr[i]
		c.remove(e)
		mm.releaseRetainedEntryLocked(e)
		c.stats.evictOverlap++
	}
}

// evictAllRetainedLocked releases all retained entries.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) evictAllRetainedLocked() {
	c := &mm.retained
	for c.oldest != nil {
		e := c.oldest
		c.remove(e)
		mm.releaseRetainedEntryLocked(e)
		c.stats.evictAll++
	}
	mm.unregisterRetainedLocked()
}

// evictAgedRetainedLocked releases the entries that were retained
// retainMaxAgeTicks or more ticks before now.
//
// +checklocks:mm.mappingMu
// +checklocksexclude:mm.activeMu
func (mm *MemoryManager) evictAgedRetainedLocked(now uint32) {
	c := &mm.retained
	for c.oldest != nil && now-c.oldest.tick >= retainMaxAgeTicks {
		e := c.oldest
		c.remove(e)
		mm.releaseRetainedEntryLocked(e)
		c.stats.evictAge++
	}
	if c.oldest == nil {
		mm.unregisterRetainedLocked()
	}
}

// unregisterRetainedLocked takes mm, whose cache must be empty, out of
// retainAger.mms.
//
// +checklocks:mm.mappingMu
func (mm *MemoryManager) unregisterRetainedLocked() {
	c := &mm.retained
	if c.registered {
		c.registered = false
		retainAger.mu.Lock()
		delete(retainAger.mms, mm)
		retainAger.mu.Unlock()
	}
}
