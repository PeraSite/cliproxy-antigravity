package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Antigravity reports per-account usage limits through the `/usage` slash command:
// models are grouped, and every group has a weekly and a five-hour bucket.

type agyLimitBucket struct {
	ID                string   `json:"id"`
	Name              string   `json:"name"`
	Description       string   `json:"description"`
	Window            string   `json:"window"`
	Disabled          bool     `json:"disabled"`
	RemainingFraction *float64 `json:"remaining_fraction"`
	ResetTime         string   `json:"reset_time"`
}

type agyLimitGroup struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	Buckets     []agyLimitBucket `json:"buckets"`
}

type agyLimits struct {
	Description string          `json:"description"`
	Groups      []agyLimitGroup `json:"groups"`
}

type agyUsageCommandOutput struct {
	Status  string `json:"status"`
	Error   string `json:"error"`
	Command *struct {
		Name string    `json:"name"`
		Data agyLimits `json:"data"`
	} `json:"command"`
}

// exhausted reports whether an enabled bucket has no quota left and has not reset yet.
func (b agyLimitBucket) exhausted(now time.Time) bool {
	if b.Disabled || b.RemainingFraction == nil || *b.RemainingFraction > 0 {
		return false
	}
	if reset, ok := b.resetAt(); ok && !reset.After(now) {
		return false
	}
	return true
}

func (b agyLimitBucket) resetAt() (time.Time, bool) {
	if strings.TrimSpace(b.ResetTime) == "" {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, b.ResetTime)
	return t, err == nil
}

// groupModelSlugs returns slugified model names from "Models within this group: A, B, C".
func (g agyLimitGroup) groupModelSlugs() []string {
	desc := g.Description
	if idx := strings.IndexByte(desc, ':'); idx >= 0 {
		desc = desc[idx+1:]
	}
	var slugs []string
	for _, name := range strings.Split(desc, ",") {
		if slug := slugifyModelLabel(stripEffortLabel(name)); slug != "" {
			slugs = append(slugs, slug)
		}
	}
	return slugs
}

// groupForModel finds the limit group whose model list matches the native agy model,
// e.g. "claude-opus-4-6-thinking" belongs to the group listing "Claude Opus 4.6".
func (l *agyLimits) groupForModel(nativeModel string) *agyLimitGroup {
	if l == nil {
		return nil
	}
	slug := slugifyModelLabel(nativeModel)
	if slug == "" {
		return nil
	}
	var best *agyLimitGroup
	bestLen := 0
	for i := range l.Groups {
		for _, candidate := range l.Groups[i].groupModelSlugs() {
			if (slug == candidate || strings.HasPrefix(slug, candidate+"-")) && len(candidate) > bestLen {
				best = &l.Groups[i]
				bestLen = len(candidate)
			}
		}
	}
	return best
}

func parseAgyUsageOutput(raw []byte) (agyLimits, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return agyLimits{}, fmt.Errorf("empty stdout")
	}
	var out agyUsageCommandOutput
	if err := json.Unmarshal(trimmed, &out); err != nil {
		// Fall back to the last JSON line if agy printed anything before the result.
		lines := bytes.Split(trimmed, []byte("\n"))
		if errLine := json.Unmarshal(bytes.TrimSpace(lines[len(lines)-1]), &out); errLine != nil {
			return agyLimits{}, fmt.Errorf("decode usage output: %w", err)
		}
	}
	if !strings.EqualFold(out.Status, "SUCCESS") {
		return agyLimits{}, fmt.Errorf("usage command ended with status %q: %s", out.Status, out.Error)
	}
	if out.Command == nil || len(out.Command.Data.Groups) == 0 {
		return agyLimits{}, fmt.Errorf("usage command returned no limit groups")
	}
	return out.Command.Data, nil
}

func fetchAgyLimits(cfg pluginConfig) (agyLimits, error) {
	if err := validateBinaryPath(cfg.BinaryPath); err != nil {
		return agyLimits{}, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	// Slash commands are deliberately enabled here: the prompt is our fixed "/usage", never client text.
	binPath := resolveBinaryPath(cfg.BinaryPath)
	cmd := exec.CommandContext(ctx, binPath, "--output-format", "json", "--print-timeout", "30s")
	if cfg.Workdir != "" {
		cmd.Dir = cfg.Workdir
	}
	applyAccountEnv(cmd, cfg)
	configureSysProcAttr(cmd)
	cmd.Stdin = strings.NewReader("/usage\n")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return agyLimits{}, classifyAgyError(err, stderr.String())
	}
	activeProcesses.add(cmd)
	errWait := cmd.Wait()
	activeProcesses.remove(cmd)

	limits, err := parseAgyUsageOutput(stdout.Bytes())
	if err != nil {
		if errWait != nil {
			return agyLimits{}, classifyAgyError(errWait, stderr.String())
		}
		return agyLimits{}, err
	}
	return limits, nil
}

type limitsCache struct {
	sync.Mutex
	limits     *agyLimits
	fetchedAt  time.Time
	binaryPath string
	lastErr    error
	stale      bool
	refreshing bool
}

// limitsState holds one cache per account home ("" is the CLIProxyAPI process HOME).
var limitsState = struct {
	sync.Mutex
	byHome map[string]*limitsCache
}{byHome: map[string]*limitsCache{}}

// fetchLimitsFunc is swapped out in tests.
var fetchLimitsFunc = fetchAgyLimits

func limitsRefreshInterval(cfg pluginConfig) time.Duration {
	d, err := time.ParseDuration(cfg.LimitsRefreshInterval)
	if err != nil || d <= 0 {
		return time.Minute
	}
	return d
}

func limitsCacheFor(cfg pluginConfig) *limitsCache {
	limitsState.Lock()
	defer limitsState.Unlock()
	c := limitsState.byHome[cfg.AccountHome]
	if c == nil {
		c = &limitsCache{}
		limitsState.byHome[cfg.AccountHome] = c
	}
	return c
}

func invalidateLimits() {
	limitsState.Lock()
	limitsState.byHome = map[string]*limitsCache{}
	limitsState.Unlock()
}

// markLimitsStale forces the next lookup to refresh, e.g. after agy reports a quota error.
func markLimitsStale() {
	limitsState.Lock()
	defer limitsState.Unlock()
	for _, c := range limitsState.byHome {
		c.Lock()
		c.stale = true
		c.Unlock()
	}
}

func (c *limitsCache) needsRefreshLocked(cfg pluginConfig) bool {
	return c.stale || c.binaryPath != cfg.BinaryPath || time.Since(c.fetchedAt) >= limitsRefreshInterval(cfg)
}

func (c *limitsCache) store(cfg pluginConfig, limits agyLimits, err error) {
	c.Lock()
	defer c.Unlock()
	binaryChanged := c.binaryPath != cfg.BinaryPath
	c.refreshing = false
	c.fetchedAt = time.Now()
	c.binaryPath = cfg.BinaryPath
	c.stale = false
	c.lastErr = err
	if err == nil {
		c.limits = &limits
	} else if binaryChanged {
		c.limits = nil
	}
}

// currentLimits returns the cached limits, refreshing synchronously when they are stale.
func currentLimits(cfg pluginConfig) (*agyLimits, time.Time, error) {
	c := limitsCacheFor(cfg)
	c.Lock()
	if !c.needsRefreshLocked(cfg) {
		limits, fetchedAt, lastErr := c.limits, c.fetchedAt, c.lastErr
		c.Unlock()
		return limits, fetchedAt, lastErr
	}
	c.refreshing = true
	c.Unlock()

	limits, err := fetchLimitsFunc(cfg)
	c.store(cfg, limits, err)

	c.Lock()
	defer c.Unlock()
	return c.limits, c.fetchedAt, c.lastErr
}

// cachedLimits never blocks on agy: it returns what is cached and refreshes in the background.
func cachedLimits(cfg pluginConfig) *agyLimits {
	c := limitsCacheFor(cfg)
	c.Lock()
	defer c.Unlock()
	if c.needsRefreshLocked(cfg) && !c.refreshing {
		c.refreshing = true
		go func() {
			limits, err := fetchLimitsFunc(cfg)
			c.store(cfg, limits, err)
		}()
	}
	if c.binaryPath != cfg.BinaryPath {
		return nil
	}
	return c.limits
}

// formatClaudeResetTime formats a reset timestamp in the phrasing Claude Code / T3 Code
// recognizes for rate-limit banners (e.g. "3pm (UTC)", "3:30pm (UTC)", or "Dec 5, 3pm (UTC)").
func formatClaudeResetTime(reset, now time.Time) string {
	u := reset.UTC()
	hour := u.Hour()
	ampm := "am"
	if hour >= 12 {
		ampm = "pm"
	}
	h12 := hour % 12
	if h12 == 0 {
		h12 = 12
	}
	timePart := fmt.Sprintf("%d%s", h12, ampm)
	if u.Minute() != 0 {
		timePart = fmt.Sprintf("%d:%02d%s", h12, u.Minute(), ampm)
	}
	if u.Sub(now) >= 24*time.Hour {
		return fmt.Sprintf("%s %d, %s (UTC)", u.Month().String()[:3], u.Day(), timePart)
	}
	return timePart + " (UTC)"
}

// formatResetAfterDuration formats a positive duration as "XhYmZs" / "YmZs" / "Zs"
// using only hours, minutes, and seconds so T3 Code's gatewayCooldownResetAt regex
// /\(reset after (?:(\d+)h ?)?(?:(\d+)m ?)?(?:(\d+)s)?\)/ parses it cleanly.
func formatResetAfterDuration(d time.Duration) string {
	secs := int64(math.Ceil(d.Seconds()))
	if secs < 1 {
		secs = 1
	}
	h := secs / 3600
	m := (secs % 3600) / 60
	s := secs % 60
	switch {
	case h > 0:
		return fmt.Sprintf("%dh%dm%ds", h, m, s)
	case m > 0:
		return fmt.Sprintf("%dm%ds", m, s)
	default:
		return fmt.Sprintf("%ds", s)
	}
}

func formatQuotaLimitError(bucket agyLimitBucket, groupName string, now time.Time) *pluginError {
	detail := fmt.Sprintf("Antigravity %s limit for %s is exhausted", nonEmpty(bucket.Window, bucket.ID), groupName)
	retryAfter := 0
	msg := detail
	if reset, ok := bucket.resetAt(); ok && reset.After(now) {
		remaining := reset.Sub(now)
		retryAfter = int(math.Ceil(remaining.Seconds()))
		msg = fmt.Sprintf("You've hit your limit · resets %s (%s; resets at %s) (reset after %s)",
			formatClaudeResetTime(reset, now),
			detail,
			reset.UTC().Format(time.RFC3339),
			formatResetAfterDuration(remaining),
		)
	}
	return &pluginError{
		Code:              "agy_quota_exhausted",
		Message:           msg,
		HTTPStatus:        http.StatusTooManyRequests,
		Retryable:         true,
		RetryAfterSeconds: retryAfter,
	}
}

// peekCachedLimits returns the currently cached limits without spawning a background refresh.
func peekCachedLimits(cfg pluginConfig) *agyLimits {
	c := limitsCacheFor(cfg)
	c.Lock()
	defer c.Unlock()
	if c.binaryPath != cfg.BinaryPath {
		return nil
	}
	return c.limits
}

// enrichQuotaError attaches accurate RetryAfterSeconds and T3-Code-compatible
// "(reset after XhYmZs)" phrasing to upstream 429 / quota errors when limits tracking
// knows (or can freshly fetch) the bucket's reset timestamp.
func enrichQuotaError(cfg pluginConfig, nativeModel string, err error) error {
	if err == nil || !cfg.LimitsTracking {
		return err
	}
	var pe *pluginError
	if !errors.As(err, &pe) || pe.HTTPStatus != http.StatusTooManyRequests {
		return err
	}
	if pe.RetryAfterSeconds > 0 && strings.Contains(pe.Message, "(reset after ") {
		return err
	}
	now := time.Now()
	limits := peekCachedLimits(cfg)
	group := limits.groupForModel(nativeModel)
	hasExhausted := false
	if group != nil {
		for i := range group.Buckets {
			if group.Buckets[i].exhausted(now) {
				hasExhausted = true
				break
			}
		}
	}
	// If limits aren't cached yet (e.g. fresh restart) or still show non-zero quota
	// from before this 429, refresh synchronously once so we get the real reset_time.
	if limits == nil || !hasExhausted {
		markAccountLimitsStale(cfg)
		if fresh, _, fetchErr := currentLimits(cfg); fetchErr == nil && fresh != nil {
			limits = fresh
			group = limits.groupForModel(nativeModel)
			now = time.Now()
		}
	}
	if group == nil {
		return err
	}
	var chosen *agyLimitBucket
	for i := range group.Buckets {
		b := &group.Buckets[i]
		if b.exhausted(now) {
			chosen = b
			break
		}
	}
	if chosen == nil {
		// Pick the soonest future reset in this model's group (typically the 5h window).
		var soonest time.Time
		for i := range group.Buckets {
			b := &group.Buckets[i]
			if reset, ok := b.resetAt(); ok && reset.After(now) {
				if chosen == nil || reset.Before(soonest) {
					chosen = b
					soonest = reset
				}
			}
		}
	}
	if chosen == nil {
		return err
	}
	enriched := formatQuotaLimitError(*chosen, group.Name, now)
	if enriched.RetryAfterSeconds > 0 {
		return enriched
	}
	return err
}

// checkModelLimits rejects a request up front when the model's quota group is known to be exhausted.
func checkModelLimits(cfg pluginConfig, nativeModel string) error {
	if !cfg.LimitsTracking || !cfg.EnforceLimits {
		return nil
	}
	group := cachedLimits(cfg).groupForModel(nativeModel)
	if group == nil {
		return nil
	}
	now := time.Now()
	for _, b := range group.Buckets {
		if !b.exhausted(now) {
			continue
		}
		return formatQuotaLimitError(b, group.Name, now)
	}
	return nil
}

// limitHeaders describes the quota group of a model as response headers.
func limitHeaders(cfg pluginConfig, nativeModel string) http.Header {
	if !cfg.LimitsTracking {
		return nil
	}
	group := cachedLimits(cfg).groupForModel(nativeModel)
	if group == nil {
		return nil
	}
	h := http.Header{}
	h.Set("X-AGY-Limit-Group", group.Name)
	for _, b := range group.Buckets {
		window := strings.TrimSpace(b.Window)
		if window == "" {
			window = b.ID
		}
		prefix := "X-AGY-Limit-" + http.CanonicalHeaderKey(window)
		switch {
		case b.Disabled:
			h.Set(prefix+"-Remaining", "disabled")
		case b.RemainingFraction != nil:
			h.Set(prefix+"-Remaining", formatPercent(*b.RemainingFraction))
		}
		if reset, ok := b.resetAt(); ok {
			h.Set(prefix+"-Reset", reset.UTC().Format(time.RFC3339))
		}
	}
	return h
}

func formatPercent(fraction float64) string {
	return strconv.FormatFloat(math.Round(fraction*1000)/10, 'f', -1, 64) + "%"
}

func mergeHeaders(dst, src http.Header) {
	for k, values := range src {
		for _, v := range values {
			dst.Add(k, v)
		}
	}
}

const limitsManagementPath = "/agy/limits"

// Management API wire types. The host's structs carry no json tags, so Go field names are the keys.
type managementRegistrationResponse struct {
	Routes    []managementRoute `json:"routes,omitempty"`
	Resources []resourceRoute   `json:"resources,omitempty"`
}

// resourceRoute is a browser page served without management auth, listed in the UI sidebar.
type resourceRoute struct {
	Path        string
	Menu        string
	Description string
}

type managementRoute struct {
	Method      string
	Path        string
	Description string
}

type managementRequest struct {
	Method  string
	Path    string
	Headers http.Header
	Query   map[string][]string
	Body    []byte
}

type managementResponse struct {
	StatusCode int
	Headers    http.Header
	Body       []byte
}

type limitsReport struct {
	Provider    string          `json:"provider"`
	Tracking    bool            `json:"tracking"`
	FetchedAt   string          `json:"fetched_at,omitempty"`
	Description string          `json:"description,omitempty"`
	Groups      []agyLimitGroup `json:"groups"`
	Error       string          `json:"error,omitempty"`
}

func handleManagement(req managementRequest) managementResponse {
	path := strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(req.Path), "/v0/management"), "/")
	// Resource pages are served without management auth: only the static page lives there.
	if page, ok := strings.CutPrefix(path, "/v0/resource/plugins/"+pluginID); ok {
		if page != accountsResourcePath {
			return jsonManagementResponse(http.StatusNotFound, map[string]string{"error": "unknown cliproxy-antigravity resource"})
		}
		return accountsPageResponse()
	}
	if method := strings.ToUpper(strings.TrimSpace(req.Method)); method != "" && method != http.MethodGet {
		return jsonManagementResponse(http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
	}
	refresh := false
	if v := firstQueryValue(req.Query, "refresh"); v != "" && v != "0" && !strings.EqualFold(v, "false") {
		refresh = true
	}

	switch path {
	case limitsManagementPath:
	case accountsManagementPath:
		resp := jsonManagementResponse(http.StatusOK, listAccounts(currentConfig(), currentAuthDir(), refresh))
		resp.Headers.Set("Cache-Control", "no-store")
		return resp
	default:
		return jsonManagementResponse(http.StatusNotFound, map[string]string{"error": "unknown cliproxy-antigravity management route"})
	}

	cfg := currentConfig()
	report := limitsReport{Provider: providerID, Tracking: cfg.LimitsTracking, Groups: []agyLimitGroup{}}
	if !cfg.LimitsTracking {
		return jsonManagementResponse(http.StatusOK, report)
	}
	if refresh {
		markAccountLimitsStale(cfg)
	}
	limits, fetchedAt, err := currentLimits(cfg)
	if limits != nil {
		report.Description = limits.Description
		report.Groups = limits.Groups
	}
	if !fetchedAt.IsZero() {
		report.FetchedAt = fetchedAt.UTC().Format(time.RFC3339)
	}
	status := http.StatusOK
	if err != nil {
		report.Error = err.Error()
		if limits == nil {
			status = http.StatusBadGateway
		}
	}
	return jsonManagementResponse(status, report)
}

func firstQueryValue(query map[string][]string, key string) string {
	if values := query[key]; len(values) > 0 {
		return strings.TrimSpace(values[0])
	}
	return ""
}

func jsonManagementResponse(status int, body any) managementResponse {
	raw, _ := json.Marshal(body)
	return managementResponse{
		StatusCode: status,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
		Body:       raw,
	}
}

// Quota provider wire types (CLIProxyAPI's pluginapi.Quota* structs).
type quotaDescribeResponse struct {
	SupportedProviders []string `json:"supported_providers,omitempty"`
	DisplayName        string   `json:"display_name,omitempty"`
	SupportsReset      bool     `json:"supports_reset,omitempty"`
}

// quotaFetchRequest is the subset of pluginapi.QuotaFetchRequest needed to pick the account.
type quotaFetchRequest struct {
	Metadata map[string]any `json:"metadata,omitempty"`
}

type quotaFetchResponse struct {
	Groups []quotaGroup `json:"groups,omitempty"`
}

type quotaGroup struct {
	DisplayName string        `json:"displayName,omitempty"`
	Buckets     []quotaBucket `json:"buckets,omitempty"`
}

type quotaBucket struct {
	Window            string  `json:"window,omitempty"`
	RemainingFraction float64 `json:"remainingFraction"`
	ResetTime         string  `json:"resetTime,omitempty"`
	Description       string  `json:"description,omitempty"`
}

type quotaResetResponse struct {
	Success bool   `json:"success"`
	Message string `json:"message,omitempty"`
}

func quotaFetchFromLimits(limits *agyLimits) quotaFetchResponse {
	var out quotaFetchResponse
	for _, g := range limits.Groups {
		group := quotaGroup{DisplayName: g.Name}
		for _, b := range g.Buckets {
			remaining := 1.0
			if b.RemainingFraction != nil && !b.Disabled {
				remaining = *b.RemainingFraction
			}
			group.Buckets = append(group.Buckets, quotaBucket{
				Window:            nonEmpty(b.Window, b.ID),
				RemainingFraction: remaining,
				ResetTime:         b.ResetTime,
				Description:       nonEmpty(b.Description, b.Name),
			})
		}
		out.Groups = append(out.Groups, group)
	}
	return out
}
