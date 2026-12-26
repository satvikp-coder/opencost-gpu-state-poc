package classifier

import (
	"bufio"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

// PromSample represents one parsed line from a Prometheus / OpenMetrics text exposition scrape.
type PromSample struct {
	Name   string
	Labels map[string]string
	Value  float64
}

// ScrapedGPU aggregates raw metric values for a single GPU identity from a /metrics scrape.
type ScrapedGPU struct {
	Key    string
	Labels map[string]string
	Raw    map[string]*float64
}

// Sample converts the scraped raw metrics into a sanitized classifier Sample.
func (g ScrapedGPU) Sample() Sample {
	return SampleFromMetricMap(g.Raw)
}

// ParsePromText parses Prometheus / OpenMetrics text exposition lines into PromSample records.
// Comment lines (# HELP, # TYPE, # EOF) and blank lines are skipped.
func ParsePromText(r io.Reader) ([]PromSample, error) {
	scanner := bufio.NewScanner(r)
	var out []PromSample
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		s, err := parsePromLine(line)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", lineNum, err)
		}
		out = append(out, s)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scan prom text: %w", err)
	}
	return out, nil
}

func parsePromLine(line string) (PromSample, error) {
	labels := make(map[string]string)
	var name, rest string

	if braceStart := strings.IndexByte(line, '{'); braceStart >= 0 {
		name = strings.TrimSpace(line[:braceStart])
		braceEnd := findClosingBrace(line, braceStart)
		if braceEnd < 0 {
			return PromSample{}, fmt.Errorf("unclosed label brace")
		}
		labelStr := line[braceStart+1 : braceEnd]
		if err := parseLabels(labelStr, labels); err != nil {
			return PromSample{}, err
		}
		rest = strings.TrimSpace(line[braceEnd+1:])
	} else {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return PromSample{}, fmt.Errorf("expected metric and value")
		}
		name = fields[0]
		rest = strings.Join(fields[1:], " ")
	}

	if name == "" {
		return PromSample{}, fmt.Errorf("empty metric name")
	}
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return PromSample{}, fmt.Errorf("missing value for metric %q", name)
	}
	val, err := parsePromValue(fields[0])
	if err != nil {
		return PromSample{}, fmt.Errorf("invalid value %q for metric %q: %w", fields[0], name, err)
	}
	return PromSample{Name: name, Labels: labels, Value: val}, nil
}

func findClosingBrace(s string, start int) int {
	inQuote := false
	escaped := false
	for i := start + 1; i < len(s); i++ {
		c := s[i]
		if escaped {
			escaped = false
			continue
		}
		if c == '\\' && inQuote {
			escaped = true
			continue
		}
		if c == '"' {
			inQuote = !inQuote
			continue
		}
		if c == '}' && !inQuote {
			return i
		}
	}
	return -1
}

func parseLabels(s string, dst map[string]string) error {
	s = strings.TrimSpace(s)
	i := 0
	for i < len(s) {
		for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == ',') {
			i++
		}
		if i >= len(s) {
			break
		}
		eq := strings.IndexByte(s[i:], '=')
		if eq < 0 {
			return fmt.Errorf("malformed label pair near %q", s[i:])
		}
		key := strings.TrimSpace(s[i : i+eq])
		i += eq + 1
		for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
			i++
		}
		if i >= len(s) || s[i] != '"' {
			return fmt.Errorf("label %q value must be quoted", key)
		}
		i++
		var b strings.Builder
		closed := false
		for i < len(s) {
			c := s[i]
			if c == '\\' && i+1 < len(s) {
				switch s[i+1] {
				case 'n':
					b.WriteByte('\n')
				case '\\':
					b.WriteByte('\\')
				case '"':
					b.WriteByte('"')
				default:
					b.WriteByte(s[i+1])
				}
				i += 2
				continue
			}
			if c == '"' {
				i++
				closed = true
				break
			}
			b.WriteByte(c)
			i++
		}
		if !closed {
			return fmt.Errorf("unclosed quote for label %q", key)
		}
		dst[key] = b.String()
	}
	return nil
}

func parsePromValue(raw string) (float64, error) {
	switch raw {
	case "NaN", "nan":
		return strconv.ParseFloat("NaN", 64)
	case "+Inf", "Inf":
		return strconv.ParseFloat("+Inf", 64)
	case "-Inf":
		return strconv.ParseFloat("-Inf", 64)
	default:
		return strconv.ParseFloat(raw, 64)
	}
}

func gpuIdentityKey(labels map[string]string) string {
	if uuid := labels["UUID"]; uuid != "" {
		return uuid
	}
	host := labels["Hostname"]
	gpu := labels["gpu"]
	if host != "" || gpu != "" {
		return fmt.Sprintf("%s/gpu=%s", host, gpu)
	}
	return "default"
}

// GroupPromSamplesByGPU groups parsed Prometheus samples by GPU identity and returns them sorted by key.
func GroupPromSamplesByGPU(samples []PromSample) []ScrapedGPU {
	byKey := make(map[string]*ScrapedGPU)
	for _, s := range samples {
		key := gpuIdentityKey(s.Labels)
		g, ok := byKey[key]
		if !ok {
			lblCopy := make(map[string]string, len(s.Labels))
			for k, v := range s.Labels {
				lblCopy[k] = v
			}
			g = &ScrapedGPU{
				Key:    key,
				Labels: lblCopy,
				Raw:    make(map[string]*float64),
			}
			byKey[key] = g
		}
		v := s.Value
		g.Raw[s.Name] = &v
	}

	keys := make([]string, 0, len(byKey))
	for k := range byKey {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	out := make([]ScrapedGPU, 0, len(keys))
	for _, k := range keys {
		out = append(out, *byKey[k])
	}
	return out
}
