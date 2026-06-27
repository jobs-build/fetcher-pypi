// Command fetch is the JOBS PyPI fetcher: it downloads one wheel or sdist from
// its uv.lock URL, verifies its sha256, and either writes the raw .whl into
// JOBS_OUTPUT_DIR (a one-entry wheelhouse the recipe merges via --find-links)
// or extracts a .tar.gz sdist with the top-level directory stripped so the
// package root lands directly at JOBS_OUTPUT_DIR.
// Conforms to the fetcher contract (import.md §3.3): JOBS_FETCH_PARAMS in,
// JOBS_OUTPUT_DIR out, exit 0=success / 75=retryable / other=hard. Statically
// linked (CGO disabled), so it runs as a network-capable host subprocess.
package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	exitOK        = 0
	exitHard      = 1
	exitRetryable = 75
)

// params is the JOBS_FETCH_PARAMS JSON payload.
type params struct {
	URL      string `json:"url"`
	Filename string `json:"filename"`
	Sha256   string `json:"sha256"`
	Name     string `json:"name"`
	Version  string `json:"version"`
}

func main() { os.Exit(run(os.Getenv, os.Stderr)) }

// run is the testable entrypoint.
func run(getenv func(string) string, stderr io.Writer) int {
	outDir := getenv("JOBS_OUTPUT_DIR")
	if outDir == "" {
		fmt.Fprintln(stderr, "JOBS_OUTPUT_DIR not set")
		return exitHard
	}
	var p params
	if err := json.Unmarshal([]byte(getenv("JOBS_FETCH_PARAMS")), &p); err != nil {
		fmt.Fprintf(stderr, "params: %v\n", err)
		return exitHard
	}
	if p.URL == "" || p.Filename == "" || p.Sha256 == "" {
		fmt.Fprintln(stderr, "params: url, filename and sha256 are required")
		return exitHard
	}
	if filepath.Base(p.Filename) != p.Filename {
		fmt.Fprintf(stderr, "unsafe filename %q\n", p.Filename)
		return exitHard
	}
	data, retryable, err := download(p.URL)
	if err != nil {
		fmt.Fprintln(stderr, err)
		if retryable {
			return exitRetryable
		}
		return exitHard
	}
	if err := verifyAndWrite(data, p, outDir); err != nil {
		fmt.Fprintln(stderr, err)
		return exitHard // bad pinned content / unsafe filename — not transient
	}
	return exitOK
}

// download fetches the wheel. The bool reports whether a failure is retryable
// (network error, 5xx, or 429).
func download(url string) ([]byte, bool, error) {
	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Get(url)
	if err != nil {
		return nil, true, fmt.Errorf("GET %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		retryable := resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500
		return nil, retryable, fmt.Errorf("GET %s: status %d", url, resp.StatusCode)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, true, fmt.Errorf("read body: %w", err)
	}
	return data, false, nil
}

// verifyAndWrite checks sha256(data) == p.Sha256, then dispatches on the
// artifact type indicated by p.Filename:
//   - .whl         → write the raw file into outDir (wheelhouse entry).
//   - .tar.gz/.tgz → extract the gzip-tar into outDir, stripping the single
//     top-level <name>-<version>/ directory so the package root lands at outDir.
//   - anything else → hard error (unsupported, out of scope for sdist builds).
//
// The sha256 is verified on the downloaded bytes before any extraction.
func verifyAndWrite(data []byte, p params, outDir string) error {
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != p.Sha256 {
		return fmt.Errorf("sha256 mismatch for %s: got %s want %s", p.Filename, got, p.Sha256)
	}
	switch {
	case strings.HasSuffix(p.Filename, ".whl"):
		// filename is pre-validated by run() (no path separators)
		return os.WriteFile(filepath.Join(outDir, p.Filename), data, 0o644)
	case strings.HasSuffix(p.Filename, ".tar.gz") || strings.HasSuffix(p.Filename, ".tgz"):
		return extractSdist(data, outDir)
	default:
		return fmt.Errorf("unsupported artifact type %q (only .whl and .tar.gz sdists are supported)", p.Filename)
	}
}

// extractSdist unpacks a gzip-tar sdist into outDir, stripping the single
// top-level directory (e.g. "pkg-1.0/") from every entry so that
// pkg-1.0/setup.py → outDir/setup.py.
func extractSdist(data []byte, outDir string) error {
	gz, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("gunzip: %w", err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("tar: %w", err)
		}

		// Safety check on the raw path before any manipulation.
		clean := filepath.Clean(hdr.Name)
		if strings.HasPrefix(clean, "..") || filepath.IsAbs(clean) {
			return fmt.Errorf("unsafe path in archive: %q", hdr.Name)
		}

		// Strip the leading top-level directory component.
		// e.g. "pkg-1.0/setup.py" → "setup.py"; "pkg-1.0/" → "" (skip).
		parts := strings.SplitN(filepath.ToSlash(clean), "/", 2)
		if len(parts) < 2 || parts[1] == "" {
			// bare top-level dir entry — skip
			continue
		}
		rel := parts[1]

		// Re-validate the stripped path.
		relClean := filepath.Clean(rel)
		if strings.HasPrefix(relClean, "..") || filepath.IsAbs(relClean) {
			return fmt.Errorf("unsafe stripped path in archive: %q", hdr.Name)
		}
		dst := filepath.Join(outDir, relClean)

		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				return err
			}
			f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
			if err != nil {
				return err
			}
			if _, err := io.Copy(f, tr); err != nil {
				f.Close()
				return err
			}
			f.Close()
		}
	}
	return nil
}
