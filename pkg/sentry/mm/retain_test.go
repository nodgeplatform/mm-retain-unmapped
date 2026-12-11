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

//go:build amd64
// +build amd64

package mm

import (
	"os"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
	"gvisor.dev/gvisor/pkg/context"
	"gvisor.dev/gvisor/pkg/hostarch"
	"gvisor.dev/gvisor/pkg/memutil"
	"gvisor.dev/gvisor/pkg/sentry/arch"
	"gvisor.dev/gvisor/pkg/sentry/limits"
	"gvisor.dev/gvisor/pkg/sentry/memmap"
	"gvisor.dev/gvisor/pkg/sentry/pgalloc"
	"gvisor.dev/gvisor/pkg/sentry/platform"
)

// retainTestAS is an AddressSpace that records what it is asked to map and
// unmap. Any other call panics (nil embedded interface).
type retainTestAS struct {
	platform.AddressSpace
	maps     int
	unmapped []hostarch.AddrRange
}

func (as *retainTestAS) MapFile(addr hostarch.Addr, f memmap.File, fr memmap.FileRange, at hostarch.AccessType, precommit bool) error {
	as.maps++
	return nil
}

func (as *retainTestAS) Unmap(addr hostarch.Addr, length uint64) {
	as.unmapped = append(as.unmapped, hostarch.AddrRange{Start: addr, End: addr + hostarch.Addr(length)})
}

func (as *retainTestAS) Release()  {}
func (as *retainTestAS) PreFork()  {}
func (as *retainTestAS) PostFork() {}

// unmapCovers returns true if some Unmap call covered ar.
func (as *retainTestAS) unmapCovers(ar hostarch.AddrRange) bool {
	for _, u := range as.unmapped {
		if u.IsSupersetOf(ar) {
			return true
		}
	}
	return false
}

// retainTestPlatform is a Platform that hands out one retainTestAS.
type retainTestPlatform struct {
	platform.Platform
	as        *retainTestAS
	handedOut bool
}

func (*retainTestPlatform) SupportsAddressSpaceIO() bool  { return false }
func (*retainTestPlatform) MapUnit() uint64               { return 0 }
func (*retainTestPlatform) MinUserAddress() hostarch.Addr { return 0x10000 }
func (*retainTestPlatform) MaxUserAddress() hostarch.Addr { return 1 << 46 }
func (p *retainTestPlatform) NewAddressSpace(platform.AddressSpaceOptions) (platform.AddressSpace, error) {
	// The first is the one the test looks at; a forked child gets its own.
	if as := p.as; !p.handedOut {
		p.handedOut = true
		return as, nil
	}
	return &retainTestAS{}, nil
}

// retainTestPage is the page size; an untyped constant, which
// hostarch.PageSize is not on arm64 (hence the build constraint above).
const retainTestPage = 4096

// retainTest is one MemoryManager with retained mappings enabled.
type retainTest struct {
	t   testing.TB
	ctx context.Context
	mm  *MemoryManager
	as  *retainTestAS
}

// newRetainTest returns a MemoryManager that may retain limitPages pages.
func newRetainTest(t testing.TB, limitPages uint64) *retainTest {
	t.Helper()
	fd, err := memutil.CreateMemFD("retain-test", 0)
	if err != nil {
		t.Fatalf("CreateMemFD: %v", err)
	}
	mf, err := pgalloc.NewMemoryFile(os.NewFile(uintptr(fd), "retain-test"), pgalloc.MemoryFileOpts{})
	if err != nil {
		t.Fatalf("NewMemoryFile: %v", err)
	}
	as := &retainTestAS{}
	mm, err := NewMemoryManager(&retainTestPlatform{as: as}, mf)
	if err != nil {
		t.Fatalf("NewMemoryManager: %v", err)
	}
	mm.layout = arch.MmapLayout{
		MinAddr:          0x10000,
		MaxAddr:          1 << 46,
		BottomUpBase:     0x10000,
		TopDownBase:      1 << 46,
		DefaultDirection: arch.MmapBottomUp,
	}
	ctx := context.WithValue(context.Background(), limits.CtxLimits, limits.NewLimitSet())

	// Set the limit directly: SetRetainUnmapped would also start the ager,
	// which the tests drive by hand through retainAgeAll.
	oldLimit := retainLimitBytes
	retainLimitBytes = limitPages * retainTestPage
	t.Cleanup(func() {
		mm.DecUsers(ctx)
		if n := keptPages(mm); n != 0 {
			t.Errorf("after teardown: %d kept pages", n)
		}
		if cacheOf(mm).bytes != 0 || cacheOf(mm).registered {
			t.Errorf("after teardown: %d bytes retained, registered for ageing = %t", cacheOf(mm).bytes, cacheOf(mm).registered)
		}
		retainLimitBytes = oldLimit
		mf.Destroy()
	})
	return &retainTest{t: t, ctx: ctx, mm: mm, as: as}
}

// mmap maps pages pages of plain anonymous read/write memory.
func (r *retainTest) mmap(pages uint64) hostarch.Addr {
	r.t.Helper()
	addr, err := r.mm.MMap(r.ctx, memmap.MMapOpts{
		Length:   pages * retainTestPage,
		Private:  true,
		Perms:    hostarch.ReadWrite,
		MaxPerms: hostarch.AnyAccess,
		NameMut:  memmap.NameMutAnon,
	})
	if err != nil {
		r.t.Fatalf("MMap(%d pages): %v", pages, err)
	}
	return addr
}

func (r *retainTest) munmap(addr hostarch.Addr, pages uint64) {
	r.t.Helper()
	if err := r.mm.MUnmap(r.ctx, addr, pages*retainTestPage); err != nil {
		r.t.Fatalf("MUnmap(%#x, %d pages): %v", addr, pages, err)
	}
	r.check()
}

// page returns the sentry's view of the page at addr, which must be mapped
// and have a pma.
//
// +checklocksignore
func (r *retainTest) page(addr hostarch.Addr) []byte {
	r.t.Helper()
	pseg := r.mm.pmas.FindSegment(addr)
	if !pseg.Ok() {
		r.t.Fatalf("no pma at %#x", addr)
	}
	off := pseg.ValuePtr().off + uint64(addr-pseg.Start())
	bs, err := r.mm.mf.MapInternal(memmap.FileRange{Start: off, End: off + retainTestPage}, hostarch.ReadWrite)
	if err != nil {
		r.t.Fatalf("MapInternal: %v", err)
	}
	return bs.Head().ToSlice()
}

// resident returns true if the host holds the page at addr.
func (r *retainTest) resident(addr hostarch.Addr) bool {
	r.t.Helper()
	var vec [1]byte
	p := r.page(addr)
	if _, _, errno := unix.Syscall(unix.SYS_MINCORE, uintptr(unsafe.Pointer(&p[0])), uintptr(len(p)), uintptr(unsafe.Pointer(&vec[0]))); errno != 0 {
		r.t.Fatalf("mincore: %v", errno)
	}
	return vec[0]&1 != 0
}

// check asserts the invariants of the cache.
//
// +checklocksignore
func (r *retainTest) check() {
	r.t.Helper()
	c := cacheOf(r.mm)
	var bytes uint64
	n := 0
	for e := c.oldest; e != nil; e = e.newer {
		n++
		bytes += uint64(e.ar.Length())
		if vseg := r.mm.vmas.LowerBoundSegment(e.ar.Start); vseg.Ok() && vseg.Start() < e.ar.End {
			r.t.Errorf("vma %v overlaps retained entry %v", vseg.Range(), e.ar)
		}
		if pseg := r.mm.pmas.LowerBoundSegment(e.ar.Start); pseg.Ok() && pseg.Start() < e.ar.End {
			r.t.Errorf("pma %v overlaps retained entry %v", pseg.Range(), e.ar)
		}
		var covered hostarch.Addr
		for _, p := range e.pieces {
			covered += p.ar.Length()
		}
		if covered != e.ar.Length() {
			r.t.Errorf("entry %v: pieces cover %d bytes", e.ar, covered)
		}
	}
	if n != len(c.byAddr) {
		r.t.Errorf("%d entries in the retention list, %d by address", n, len(c.byAddr))
	}
	for i := 1; i < len(c.byAddr); i++ {
		if c.byAddr[i-1].ar.End > c.byAddr[i].ar.Start {
			r.t.Errorf("entries %v and %v overlap or are out of order", c.byAddr[i-1].ar, c.byAddr[i].ar)
		}
	}
	byLen := 0
	for l, s := range c.byLen {
		byLen += len(s)
		for _, e := range s {
			if uint64(e.ar.Length()) != l {
				r.t.Errorf("entry %v filed under length %d", e.ar, l)
			}
		}
	}
	if byLen != n {
		r.t.Errorf("%d entries in the retention list, %d by length", n, byLen)
	}
	if bytes != c.bytes {
		r.t.Errorf("cache holds %d bytes, c.bytes = %d", bytes, c.bytes)
	}
	if c.registered != (n != 0) && n != 0 {
		r.t.Errorf("cache with %d entries is not registered for ageing", n)
	}
}

// TestRetainReuse checks that munmap keeps a mapping, that the next mmap of
// that length gets it back zeroed without a platform call, and that reuse
// commits only the pages that were touched.
func TestRetainReuse(t *testing.T) {
	r := newRetainTest(t, 1024)
	const pages = 9
	addr := r.mmap(pages)
	maps := r.as.maps
	if maps == 0 {
		t.Fatalf("mmap of %d pages did not map into the AddressSpace", pages)
	}
	// Touch pages 0 and 5.
	for _, i := range []hostarch.Addr{0, 5} {
		p := r.page(addr + i*retainTestPage)
		for j := range p {
			p[j] = 0xa5
		}
	}
	vsize := r.mm.VirtualMemorySize()
	rss := r.mm.ResidentSetSize()

	r.munmap(addr, pages)
	s := &cacheOf(r.mm).stats
	if s.munmapRetained != 1 || cacheOf(r.mm).bytes != pages*retainTestPage {
		t.Fatalf("after munmap: retained %d mappings, %d bytes; want 1, %d (%+v)", s.munmapRetained, cacheOf(r.mm).bytes, pages*retainTestPage, *s)
	}
	if len(r.as.unmapped) != 0 {
		t.Errorf("munmap of a retained mapping unmapped %v from the AddressSpace", r.as.unmapped)
	}
	if got := r.mm.VirtualMemorySize(); got != vsize-pages*retainTestPage {
		t.Errorf("VirtualMemorySize after munmap = %d, want %d", got, vsize-pages*retainTestPage)
	}
	if got := r.mm.ResidentSetSize(); got != rss-pages*retainTestPage {
		t.Errorf("ResidentSetSize after munmap = %d, want %d", got, rss-pages*retainTestPage)
	}

	maps = r.as.maps

	// The same length gets it back, zeroed.
	again := r.mmap(pages)
	r.check()
	if again != addr || s.mmapReused != 1 {
		t.Fatalf("mmap of the retained length = %#x (reused=%d), want %#x", again, s.mmapReused, addr)
	}
	if r.as.maps != maps || len(r.as.unmapped) != 0 {
		t.Errorf("reuse called the AddressSpace: %d MapFile, %d Unmap", r.as.maps-maps, len(r.as.unmapped))
	}
	if got := r.mm.ResidentSetSize(); got != rss {
		t.Errorf("ResidentSetSize after reuse = %d, want %d", got, rss)
	}
	for i := hostarch.Addr(0); i < pages; i++ {
		touched := i == 0 || i == 5
		if got := r.resident(addr + i*retainTestPage); got != touched {
			t.Errorf("page %d after reuse: resident = %t, want %t", i, got, touched)
		}
		if !touched {
			continue
		}
		for j, b := range r.page(addr + i*retainTestPage) {
			if b != 0 {
				t.Fatalf("page %d byte %d after reuse = %#x, want 0", i, j, b)
			}
		}
	}
}

// TestRetainAllCommitted checks that a range found fully committed at one
// reuse is zeroed at the next one too, and that a sparse one is not taken for
// committed.
//
// +checklocksignore
func TestRetainAllCommitted(t *testing.T) {
	r := newRetainTest(t, 1024)
	const pages = 4
	addr := r.mmap(pages)
	fill := func() {
		for i := hostarch.Addr(0); i < pages; i++ {
			p := r.page(addr + i*retainTestPage)
			for j := range p {
				p[j] = 0x5a
			}
		}
	}
	// Cycle 1: one page touched. Cycles 2 and 3: all pages touched.
	r.page(addr)[0] = 1
	for cycle, want := range []bool{false, true, true} {
		r.munmap(addr, pages)
		if got := r.mmap(pages); got != addr {
			t.Fatalf("cycle %d: reuse = %#x, want %#x", cycle+1, got, addr)
		}
		if got := r.mm.pmas.FindSegment(addr).ValuePtr().allCommitted; got != want {
			t.Errorf("cycle %d: allCommitted = %t, want %t", cycle+1, got, want)
		}
		for i := hostarch.Addr(0); i < pages; i++ {
			if want != r.resident(addr+i*retainTestPage) && i != 0 {
				t.Errorf("cycle %d: page %d resident = %t, want %t", cycle+1, i, !want, want)
			}
			if !want && i != 0 {
				continue
			}
			for j, b := range r.page(addr + i*retainTestPage) {
				if b != 0 {
					t.Fatalf("cycle %d: page %d byte %d = %#x, want 0", cycle+1, i, j, b)
				}
			}
		}
		fill()
	}
}

// cacheOf returns mm's retained cache for a test to read. The tests are
// single-threaded and no ageing goroutine runs in them, so they read it
// without mm.mappingMu.
//
// +checklocksignore
func cacheOf(mm *MemoryManager) *retainCache {
	return &mm.retained
}

// keptPages returns mm's kept count in pages.
func keptPages(mm *MemoryManager) uint64 {
	mm.activeMu.Lock()
	defer mm.activeMu.Unlock()
	return mm.retainKeptBytes / retainTestPage
}

// TestRetainKeptBudget checks the bound on kept pages: under it a reused
// mapping keeps its pages, over it the mapping comes back empty, and the count
// follows unmap, partial unmap, fork and teardown.
func TestRetainKeptBudget(t *testing.T) {
	const pages = 8
	r := newRetainTest(t, 2*pages)
	sandboxPages := func() uint64 { return retainSandboxKeptBytes.Load() / retainTestPage }
	// cycle maps, fills, unmaps and maps again, and returns the address.
	cycle := func() hostarch.Addr {
		t.Helper()
		addr := r.mmap(pages)
		for i := hostarch.Addr(0); i < pages; i++ {
			r.page(addr + i*retainTestPage)[3] = 0x33
		}
		r.munmap(addr, pages)
		if got := r.mmap(pages); got != addr {
			t.Fatalf("reuse = %#x, want %#x", got, addr)
		}
		if got := r.page(addr + 2*retainTestPage)[3]; got != 0 {
			t.Fatalf("byte after reuse = %#x, want 0", got)
		}
		return addr
	}
	a := cycle()
	b := cycle()
	if !r.resident(a) || !r.resident(b+7*retainTestPage) {
		t.Errorf("under the bound the pages of a reused mapping are not committed")
	}
	if got := keptPages(r.mm); got != 2*pages || sandboxPages() != 2*pages {
		t.Fatalf("kept = %d pages (sandbox %d), want %d", got, sandboxPages(), 2*pages)
	}

	// Over the bound: handed out empty, not counted.
	c := r.mmap(pages)
	for i := hostarch.Addr(0); i < pages; i++ {
		r.page(c + i*retainTestPage)[3] = 0x33
	}
	r.munmap(c, pages)
	if got := r.mmap(pages); got != c {
		t.Fatalf("reuse = %#x, want %#x", got, c)
	}
	for i := hostarch.Addr(0); i < pages; i++ {
		if r.resident(c + i*retainTestPage) {
			t.Fatalf("over the bound page %d of a reused mapping is committed", i)
		}
	}
	if got := r.page(c + 2*retainTestPage)[3]; got != 0 {
		t.Errorf("byte after reuse over the bound = %#x, want 0", got)
	}
	if s := &cacheOf(r.mm).stats; s.reuseDecommitted != 1 || keptPages(r.mm) != 2*pages {
		t.Errorf("over the bound: decommitted reuses=%d kept=%d pages, want 1, %d", s.reuseDecommitted, keptPages(r.mm), 2*pages)
	}

	// Unmap of a whole kept mapping, then of part of another.
	r.munmap(a, pages)
	if got := keptPages(r.mm); got != pages {
		t.Errorf("after unmapping one kept mapping: kept = %d pages, want %d", got, pages)
	}
	r.munmap(b+2*retainTestPage, 3)
	if got := keptPages(r.mm); got != pages-3 || sandboxPages() != pages-3 {
		t.Errorf("after unmapping 3 pages of a kept mapping: kept = %d pages (sandbox %d), want %d", got, sandboxPages(), pages-3)
	}

	// mprotect splits pmas without changing the count.
	if err := r.mm.MProtect(b, retainTestPage, hostarch.Read, false); err != nil {
		t.Fatalf("MProtect: %v", err)
	}
	if got := keptPages(r.mm); got != pages-3 {
		t.Errorf("after mprotect: kept = %d pages, want %d", got, pages-3)
	}

	// Fork: the child shares the kept pages and counts them too.
	child, err := r.mm.Fork(r.ctx)
	if err != nil {
		t.Fatalf("Fork: %v", err)
	}
	if got := keptPages(child); got != pages-3 || sandboxPages() != 2*(pages-3) {
		t.Errorf("after fork: child kept = %d pages, sandbox %d; want %d, %d", got, sandboxPages(), pages-3, 2*(pages-3))
	}
	child.DecUsers(r.ctx)
	if got := sandboxPages(); got != pages-3 {
		t.Errorf("after the child's teardown: sandbox kept = %d pages, want %d", got, pages-3)
	}

	// The rest goes with the mappings.
	r.munmap(b, pages)
	if got := keptPages(r.mm); got != 0 || sandboxPages() != 0 {
		t.Errorf("after unmapping everything: kept = %d pages (sandbox %d), want 0", got, sandboxPages())
	}
}

// TestRetainOtherLength checks that a mapping of another length is not
// served from the cache and is not placed over a retained range either.
func TestRetainOtherLength(t *testing.T) {
	for _, dir := range []arch.MmapDirection{arch.MmapBottomUp, arch.MmapTopDown} {
		r := newRetainTest(t, 1024)
		r.mm.layout.DefaultDirection = dir
		below := r.mmap(3)
		addr := r.mmap(9)
		above := r.mmap(3)
		r.munmap(addr, 9)
		for _, pages := range []uint64{10, 2, 1} {
			other := r.mmap(pages)
			if other+hostarch.Addr(pages*retainTestPage) > addr && other < addr+9*retainTestPage {
				t.Errorf("direction %v: mmap of %d pages at %#x is over the retained range at %#x", dir, pages, other, addr)
			}
		}
		r.check()
		if s := &cacheOf(r.mm).stats; s.mmapReused != 0 || s.evictOverlap != 0 || cacheOf(r.mm).bytes != 9*retainTestPage {
			t.Errorf("direction %v: reused=%d overlap evictions=%d bytes=%d, want 0, 0, %d", dir, s.mmapReused, s.evictOverlap, cacheOf(r.mm).bytes, 9*retainTestPage)
		}
		if got := r.mmap(9); got != addr {
			t.Errorf("direction %v: mmap of the retained length = %#x, want %#x", dir, got, addr)
		}
		_, _ = below, above
	}
}

// TestRetainNoRoomElsewhere checks that a mapping that fits nowhere else is
// placed over retained ranges, which are released.
func TestRetainNoRoomElsewhere(t *testing.T) {
	r := newRetainTest(t, 1024)
	// An address space of 16 pages.
	r.mm.layout.MaxAddr = r.mm.layout.MinAddr + 16*retainTestPage
	r.mm.layout.TopDownBase = r.mm.layout.MaxAddr
	a := r.mmap(8)
	b := r.mmap(8)
	r.munmap(a, 8)
	r.munmap(b, 8)
	if _, err := r.mm.MMap(r.ctx, memmap.MMapOpts{
		Length:   12 * retainTestPage,
		Private:  true,
		Perms:    hostarch.ReadWrite,
		MaxPerms: hostarch.AnyAccess,
		NameMut:  memmap.NameMutAnon,
	}); err != nil {
		t.Fatalf("MMap of 12 pages with 16 retained pages in a 16-page address space: %v", err)
	}
	r.check()
	if s := &cacheOf(r.mm).stats; s.evictOverlap != 2 {
		t.Errorf("overlap evictions = %d, want 2", s.evictOverlap)
	}
}

// TestRetainOnlyPlainMappings checks that mappings other than plain
// anonymous read/write ones are unmapped as usual.
func TestRetainOnlyPlainMappings(t *testing.T) {
	r := newRetainTest(t, 1024)
	addr, err := r.mm.MMap(r.ctx, memmap.MMapOpts{
		Length:   4 * retainTestPage,
		Private:  true,
		Perms:    hostarch.Read,
		MaxPerms: hostarch.AnyAccess,
	})
	if err != nil {
		t.Fatalf("MMap: %v", err)
	}
	r.munmap(addr, 4)
	if s := &cacheOf(r.mm).stats; s.munmapRetained != 0 || s.missVMAKind != 1 {
		t.Errorf("munmap of a read-only mapping: retained=%d vma-kind=%d, want 0, 1", s.munmapRetained, s.missVMAKind)
	}

	// Longer than the limit.
	small := newRetainTest(t, 2)
	addr = small.mmap(3)
	small.munmap(addr, 3)
	if s := &cacheOf(small.mm).stats; s.munmapRetained != 0 || s.missTooBig != 1 {
		t.Errorf("munmap above the limit: retained=%d too-big=%d, want 0, 1", s.munmapRetained, s.missTooBig)
	}
}

// TestRetainEvictOverlap checks that a new mapping and a munmap over a
// retained range remove it from the AddressSpace.
func TestRetainEvictOverlap(t *testing.T) {
	r := newRetainTest(t, 1024)
	addr := r.mmap(4)
	r.munmap(addr, 4)
	ar := hostarch.AddrRange{Start: addr, End: addr + 4*retainTestPage}

	// A fixed mapping over part of it.
	if _, err := r.mm.MMap(r.ctx, memmap.MMapOpts{
		Length:   retainTestPage,
		Addr:     addr + retainTestPage,
		Fixed:    true,
		Unmap:    true,
		Private:  true,
		Perms:    hostarch.ReadWrite,
		MaxPerms: hostarch.AnyAccess,
	}); err != nil {
		t.Fatalf("MMap fixed: %v", err)
	}
	r.check()
	if s := &cacheOf(r.mm).stats; s.evictOverlap != 1 || cacheOf(r.mm).bytes != 0 {
		t.Fatalf("fixed mapping over a retained range: overlap evictions=%d bytes=%d, want 1, 0", s.evictOverlap, cacheOf(r.mm).bytes)
	}
	if !r.as.unmapCovers(ar) {
		t.Errorf("evicted range %v was not unmapped from the AddressSpace (unmapped: %v)", ar, r.as.unmapped)
	}

	// A second munmap of a retained range.
	addr = r.mmap(6)
	r.munmap(addr, 6)
	r.as.unmapped = nil
	r.munmap(addr, 6)
	ar = hostarch.AddrRange{Start: addr, End: addr + 6*retainTestPage}
	if s := &cacheOf(r.mm).stats; s.evictOverlap != 2 || cacheOf(r.mm).bytes != 0 {
		t.Fatalf("munmap of a retained range: overlap evictions=%d bytes=%d, want 2, 0", s.evictOverlap, cacheOf(r.mm).bytes)
	}
	if !r.as.unmapCovers(ar) {
		t.Errorf("range %v unmapped twice was not unmapped from the AddressSpace (unmapped: %v)", ar, r.as.unmapped)
	}
}

// TestRetainCapacity checks that the oldest entries make room.
func TestRetainCapacity(t *testing.T) {
	r := newRetainTest(t, 8)
	a := r.mmap(3)
	b := r.mmap(3)
	c := r.mmap(3)
	r.munmap(a, 3)
	r.munmap(b, 3)
	r.munmap(c, 3) // 9 pages > 8: a goes.
	if s := &cacheOf(r.mm).stats; s.evictCapacity != 1 || cacheOf(r.mm).bytes != 6*retainTestPage {
		t.Fatalf("capacity evictions=%d bytes=%d, want 1, %d", s.evictCapacity, cacheOf(r.mm).bytes, 6*retainTestPage)
	}
	if !r.as.unmapCovers(hostarch.AddrRange{Start: a, End: a + 3*retainTestPage}) {
		t.Errorf("the oldest entry was not the one unmapped (unmapped: %v)", r.as.unmapped)
	}
	// Most recently retained first.
	if got := r.mmap(3); got != c {
		t.Errorf("reuse = %#x, want the newest entry %#x", got, c)
	}
	if got := r.mmap(3); got != b {
		t.Errorf("reuse = %#x, want %#x", got, b)
	}
	r.check()
}

// TestRetainMaxEntries checks that the number of entries is bounded.
func TestRetainMaxEntries(t *testing.T) {
	r := newRetainTest(t, 4*retainMaxEntries)
	// Mappings of at most 2 MiB get their pmas at once, which retention
	// needs. All are mapped first: a new mapping may be placed over
	// retained ranges, which releases them. Then each page is unmapped by
	// itself.
	const chunk = 256
	const n = retainMaxEntries + 8
	var addrs []hostarch.Addr
	for i := 0; i < n; i += chunk {
		addrs = append(addrs, r.mmap(chunk))
	}
	for i := 0; i < n; i++ {
		if err := r.mm.MUnmap(r.ctx, addrs[i/chunk]+hostarch.Addr(i%chunk)*retainTestPage, retainTestPage); err != nil {
			t.Fatalf("MUnmap: %v", err)
		}
	}
	r.check()
	if s := &cacheOf(r.mm).stats; len(cacheOf(r.mm).byAddr) != retainMaxEntries || s.evictCapacity != 8 {
		t.Errorf("%d entries, %d capacity evictions; want %d, 8", len(cacheOf(r.mm).byAddr), s.evictCapacity, retainMaxEntries)
	}
}

// TestRetainAge checks that an entry that is not reused is released after
// retainMaxAgeTicks ticks, and that a reused one is not.
func TestRetainAge(t *testing.T) {
	r := newRetainTest(t, 1024)
	idle := r.mmap(4)
	busy := r.mmap(5)
	r.munmap(idle, 4)
	for tick := 1; tick <= retainMaxAgeTicks; tick++ {
		// The busy mapping is unmapped and mapped again in every tick.
		r.munmap(busy, 5)
		if tick < retainMaxAgeTicks {
			retainAgeAll()
			r.check()
			if cacheOf(r.mm).stats.evictAge != 0 {
				t.Fatalf("an entry was released after %d ticks, want %d", tick, retainMaxAgeTicks)
			}
		}
		if got := r.mmap(5); got != busy {
			t.Fatalf("tick %d: reuse = %#x, want %#x", tick, got, busy)
		}
	}
	retainAgeAll()
	r.check()
	if s := &cacheOf(r.mm).stats; s.evictAge != 1 || cacheOf(r.mm).bytes != 0 {
		t.Fatalf("after %d ticks: age evictions=%d bytes=%d, want 1, 0", retainMaxAgeTicks, s.evictAge, cacheOf(r.mm).bytes)
	}
	if !r.as.unmapCovers(hostarch.AddrRange{Start: idle, End: idle + 4*retainTestPage}) {
		t.Errorf("the aged entry was not unmapped from the AddressSpace (unmapped: %v)", r.as.unmapped)
	}
	if cacheOf(r.mm).registered {
		t.Errorf("a MemoryManager with an empty cache is still registered for ageing")
	}
}

// TestRetainSandboxBound checks that all MemoryManagers together stay within
// retainSandboxFactor times the limit.
func TestRetainSandboxBound(t *testing.T) {
	const limit = 4
	var rs []*retainTest
	for i := 0; i < retainSandboxFactor+1; i++ {
		r := newRetainTest(t, limit)
		rs = append(rs, r)
		addr := r.mmap(limit)
		r.munmap(addr, limit)
	}
	if got, want := retainSandboxBytes.Load(), uint64(retainSandboxFactor*limit*retainTestPage); got != want {
		t.Errorf("the sandbox retains %d bytes, want %d", got, want)
	}
	last := rs[len(rs)-1]
	if s := &cacheOf(last.mm).stats; s.missSandbox != 1 || s.munmapRetained != 0 {
		t.Errorf("the MemoryManager beyond the bound: retained=%d sandbox-full=%d, want 0, 1", s.munmapRetained, s.missSandbox)
	}
}
