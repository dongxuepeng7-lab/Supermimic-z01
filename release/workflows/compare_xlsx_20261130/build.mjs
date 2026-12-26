import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const dir = path.dirname(fileURLToPath(import.meta.url));
const {points, episodes, thresholds, methods, seeds} = JSON.parse(await fs.readFile(path.join(dir, 'data.json'), 'utf8'));
const wb = Workbook.create();
const [summary, time, steps, raw, hits, eps] = ['图表摘要', '按时间绘图', '按交互量绘图', '逐检查点', '达标明细', '逐动作评估'].map(name => wb.worksheets.add(name));
const C = i => String.fromCharCode(65 + i);
const r = (s, cell) => s.getRange(cell);
const ref = (s, col, n) => "'" + s.name + "'!" + col + n;
const value = (s, cell, v) => { r(s,cell).values = [[v]]; };
const formula = (s, cell, f) => { r(s,cell).formulas = [[f]]; };
const fmt = (s, range, pattern) => r(s,range).setNumberFormat(pattern);
function banner(s, n, widths, title, subtitle) {
    s.showGridLines = false;
    widths.forEach((px, i) => {r(s, C(i) + '1').format.columnWidthPx = px;});
    for (const [row, text, color, bg, sz, height] of [[1, title, '#FFFFFF', '#173F49', 15, 37],[2,subtitle,'#315963','#E4F2F0',10,31]]) {
        const rng = r(s, 'A' + row + ':' + C(n-1) + row);
        rng.merge();
        value(s, 'A' + row, text);
        rng.format.fill = bg;
        rng.format.font = {name:'Noto Sans CJK SC',bold:row===1,color,size:sz};
        rng.format.rowHeightPx = height;
        rng.format.verticalAlignment = 'center';
    }
    s.freezePanes.freezeRows(4);
}
function header(s, row, names) {
    const rng = s.getRangeByIndexes(row-1,0,1,names.length);
    rng.values = [names];
    rng.format.fill = '#286477';
    rng.format.font = { name:'Noto Sans CJK SC',bold:true,color:'#FFFFFF',size:10 };
    rng.format.verticalAlignment = 'center';
    rng.format.rowHeightPx = 29;
}
function records(s, rows) {
    for (let offset=0; offset<rows.length; offset+=500) {
        const part = rows.slice(offset,offset+500);
        s.getRangeByIndexes(offset+4,0,part.length,part[0].length).values = part;
    }
}
function filter(s, n, end, id) {
    const tb = s.tables.add('A4:' + C(n-1) + end,true,id);
    tb.style = 'TableStyleLight9';
    tb.showBandedRows = true;
}
const num = '0.000000';
const pct = '0.0000';
const int = '#,##0';

banner(raw,12,[103,88,90,135,135,147,108,105,122,138,118,142],'逐检查点原始数据｜四个面板的细线','每个方法、种子和检查点对应一行。分钟与交互量为两种横轴，完成率（0–100）与归一化评估回报为两种纵轴。');
header(raw,4,['方法','训练种子','检查点编号','训练时间 (min)','仿真转移数','仿真转移数 (百万)','完成动作数','评估动作数','完成率 (%)','归一化评估回报','训练迭代','累计训练时间 (s)']);
records(raw,points);
filter(raw,12,points.length+4,'Checkpoints');
fmt(raw,'D5:D114',num); fmt(raw,'E5:E114',int); fmt(raw,'F5:F114',num); fmt(raw,'I5:I114',pct); fmt(raw,'J5:J114',num); fmt(raw,'L5:L114',num);

banner(eps,9,[100,100,106,270,130,165,130,135,210],'逐动作评估｜每个检查点的 163 段动作','完成标记为 1 或 0。逐动作回报在来源文件中仅保留四位小数；绘图使用「逐检查点」中的完整精度汇总回报。');
header(eps,4,['方法','训练种子','检查点编号','动作标识','完成标记 (1/0)','逐动作归一化回报','有效时长 (s)','计划时长 (s)','终止原因']);
records(eps,episodes);
filter(eps,9,episodes.length+4,'EpisodeRecords');
fmt(eps,'F5:F'+(episodes.length+4),'0.0000');
fmt(eps,'G5:H'+(episodes.length+4),'0.000');

banner(hits,7,[112,110,127,132,161,157,175],'达标时间｜逐种子确认记录','连续两个检查点完成的动作数均达到门槛，即在第二个检查点确认。确认标记为 0 时，确认时间与转移数留空。');
header(hits,4,['方法','训练种子','门槛 (段/163)','确认标记 (1/0)','确认时间 (min)','确认时转移数','末次观测时间 (min)']);
records(hits,thresholds);
filter(hits,7,thresholds.length+4,'ThresholdRecords');
fmt(hits,'E5:E24',num);fmt(hits,'F5:F24',int);fmt(hits,'G5:G24',num);

const pctColumns = seeds.map(s => '完成率 % · ' + s);
const retColumns = seeds.map(s => '回报 · ' + s);
const wide = Array(10).fill(142);
banner(time,14,[100,134,170,160,...wide],'按实耗时间绘图｜左列两个面板','同一方法取五个种子均观测到的时间区间，保留其内所有检查点时刻。先逐种子线性插值，再跨种子取中位数。');
header(time,4,['方法','训练时间 (min)','完成率中位数 (%)','回报中位数',...pctColumns,...retColumns]);
banner(steps,15,[100,130,149,170,160,...wide],'按仿真交互量绘图｜右列两个面板','各训练种子的交互量相同。横轴为百万次仿真转移，粗线取五种子的中位数，最末点对应右侧面板的数字标注。');
header(steps,4,['方法','仿真转移数','仿真转移数 (百万)','完成率中位数 (%)','回报中位数',...pctColumns,...retColumns]);
let ti = 5, si = 5;
const endpoints = {};
for (const m of methods) {
    const pts = seeds.map(seed => points.map((arr, index) => ({arr,index:index+5})).filter(p => p.arr[0]===m && p.arr[1]===seed));
    const a = Math.max(...pts.map(seq=>seq[0].arr[3]));
    const b = Math.min(...pts.map(seq=>seq.at(-1).arr[3]));
    const loc = new Map(pts.flat().map(p=>[p.arr[3], p.index]));
    const grid = [...loc.keys()].filter(x => a<=x && x<=b).sort((v,z)=>v-z);
    console.log(m, 'time points:',grid.length);
    const rawcell = (p,col) => ref(raw,col,p.index);
    for(const x of grid) {
        const n=ti++;
        value(time,'A'+n,m);
        formula(time,'B'+n,'='+ref(raw,'D',loc.get(x)));
        formula(time,'C'+n,'=MEDIAN(E'+n+':I'+n+')');
        formula(time,'D'+n,'=MEDIAN(J'+n+':N'+n+')');
        pts.forEach((seq,j)=>{
            const hi = seq.findIndex(p=>p.arr[3]>=x);
            for(const [base,col] of [[4,'I'],[9,'J']]) {
                const high = seq[hi], endY = rawcell(high,col);
                let f = '=' + endY;
                if(high.arr[3]!==x) {
                    const low = seq[hi-1], lowY = rawcell(low,col), lowX = rawcell(low,'D');
                    f = '='+lowY+'+($B'+n+'-'+lowX+')/('+rawcell(high,'D')+'-'+lowX+')*('+endY+'-'+lowY+')';
                }
                formula(time,C(base+j)+n,f);
            }
        });
    }
    for(let i=0;i<pts[0].length;i++) {
        const n=si++;
        value(steps,'A'+n,m);
        formula(steps,'B'+n,'='+rawcell(pts[0][i],'E'));
        formula(steps,'C'+n,'='+rawcell(pts[0][i],'F'));
        formula(steps,'D'+n,'=MEDIAN(F'+n+':J'+n+')');
        formula(steps,'E'+n,'=MEDIAN(K'+n+':O'+n+')');
        pts.forEach((seq,j)=>{
            formula(steps,C(5+j)+n,'='+rawcell(seq[i],'I'));
            formula(steps,C(10+j)+n,'='+rawcell(seq[i],'J'));
        });
    }
    endpoints[m] = {step:si-1, rawRows:pts.map(seq=>seq.at(-1).index)};
}
fmt(time,'B5:N'+(ti-1),num);fmt(time,'C5:C'+(ti-1),pct);
fmt(steps,'B5:B'+(si-1),int);fmt(steps,'C5:O'+(si-1),num);fmt(steps,'D5:D'+(si-1),pct);
for(const [sh,cols,end] of [[time,'C',ti-1],[steps,'D',si-1]]) {
    const rng = r(sh,cols+'5:'+C(cols.charCodeAt(0)-64)+end);
    rng.format.fill = '#E8F3F0';
    rng.format.font.bold = true;
}

banner(summary,7,[166,145,152,145,139,163,125],'Z01 动作跟踪｜训练耗时与收敛表现','SuperMimic（Z01 移植版）与 B 组   ·   RTX 5080 训练 / RTX 3090 统一评估   ·   5 对训练种子');
header(summary,4,['方法','终点仿真转移数','终点用时 (min)','终点完成率 (%)','终点评估回报','139 段达标种子数','147 段达标种子数']);
for(const [i,m] of methods.entries()) {
    const n=i+5, e=endpoints[m];
    value(summary,'A'+n,m);
    formula(summary,'B'+n,'='+ref(steps,'B',e.step));
    formula(summary,'C'+n,'=MEDIAN('+e.rawRows.map(index=>ref(raw,'D',index)).join(',')+')');
    formula(summary,'D'+n,'='+ref(steps,'D',e.step));
    formula(summary,'E'+n,'='+ref(steps,'E',e.step));
    for(const [col,threshold] of [['F',139],['G',147]]) {
        formula(summary,col+n,'=COUNTIFS(\'达标明细\'!$A$5:$A$24,A'+n+',\'达标明细\'!$C$5:$C$24,'+threshold+',\'达标明细\'!$D$5:$D$24,1)');
    }
}
fmt(summary,'B5:B6',int);fmt(summary,'C5:D6','0.00');fmt(summary,'E5:E6','0.000');
header(summary,9,['方法','门槛 (段/163)','达标者用时 (min)','参加种子数','达标种子数']);
for(const [i,m] of methods.entries()){
    const n=10+i;
    value(summary,'A'+n,m);value(summary,'B'+n,139);value(summary,'D'+n,seeds.length);
    formula(summary,'E'+n,'=F'+(5+i));
    const qualifying=thresholds.map((v,j)=>({v,row:j+5})).filter(t=>t.v[0]===m && t.v[2]===139 && t.v[3]===1);
    if(qualifying.length) formula(summary,'C'+n,'=MEDIAN('+qualifying.map(t=>ref(hits,'E',t.row)).join(',')+')');
}
fmt(summary,'C10:C11','0.00');
function note(row,text) {
    const rng = r(summary,'A'+row+':G'+row);
    rng.merge();value(summary,'A'+row,text);rng.format.rowHeightPx=25;
    rng.format.font = {name:'Noto Sans CJK SC',size:10,color:'#214753'};
}
note(13,'终点时间、完成率与回报分别取五个种子的中位数。达标用时只对连续两次达到门槛的种子取中位数。');
note(14,'official 表示 SuperMimic 的 Z01 移植版；B 表示本项目 B 组。完成率以 0–100 表示，回报为统一评估所得。');
note(16,'重绘粗线｜「按时间绘图」取 B 列为横轴，C、D 列为纵轴。「按交互量绘图」取 C 列为横轴，D、E 列为纵轴。');
note(17,'重绘细线｜在「逐检查点」按方法和训练种子分组，依检查点顺序，用 D 或 F 列作横轴，I 或 J 列作纵轴。');
note(18,'追溯原始结果｜「达标明细」记录两种门槛；「逐动作评估」可按方法、训练种子和检查点筛选全部 163 段动作。');
note(20,'对应图件   output/pdf/Z01_SuperMimic_B_20261130_ZH.pdf');
note(21,'数据目录   logs/z01_compare/received/5663d34e657a391a/');
note(22,'来源文件   curves.csv、summary.json、train/s{种子}_{方法}/checkpoints.json 和 evaluation_00.json 至 evaluation_10.json');
for(const n of [5,6,10,11]) r(summary,'A'+n+':G'+n).format.rowHeightPx=26;

wb.recalculate();
const file = await SpreadsheetFile.exportXlsx(wb);
const to = path.resolve('outputs/z01_compare/Z01_SuperMimic_B_20261130_绘图数据.xlsx');
await fs.mkdir(path.dirname(to), {recursive:true});
await file.save(to);
console.log(to);
for(const [sheet,range] of [[summary,'A1:G22'],[time,'A1:J10'],[steps,'A1:J10'],[raw,'A1:L10'],[hits,'A1:G10'],[eps,'A1:I10']]) {
    const img = await wb.render({sheetName:sheet.name,range,scale:0.85,format:'png'});
    await fs.writeFile(path.join(dir,sheet.name+'.png'),new Uint8Array(await img.arrayBuffer()));
}
